import Mathlib
import VerificationKernel.Kernel.Numerics.Binary32Rank
import ExactNumerics.DBM.BoxDichotomy
import ExactNumerics.DBM.GaloisRankTransfer

/-!
# Zero-Imprecision IEEE-754 `binary32` Monotone Relational Abstract Domain

Machine-checked (`0 sorry`, 3 standard axioms `[Classical.choice, Quot.sound, propext]`, pure
`NO DATA` general-law extent) instantiation of `MonotoneCycleCertificate`'s Galois rank-transfer
engine directly onto the exact finite IEEE-754 `binary32` ordered value lattice from
`VerificationKernel.Kernel.Binary32` (`Binary32Rank`, `Binary32Projection`, `Binary32Addition`).

## Motivation & Literature Positioning (Static Analysis / Abstract Interpretation)
- **Outward-Rounded Floating-Point DBMs (`STANDARD_CLASSICAL`):** Antoine Miné (2001/2006,
  *The Octagon Abstract Domain*) closes floating-point difference-bound matrices (`x_j - x_i ≤ c`)
  via outward-rounded (`FE_UPWARD`) Floyd–Warshall, which is sound but strictly imprecise
  (accumulating rounding bloat and failing to detect machine-grid infeasibility on positive-weight
  real cycles).
- **Abstract Interpretation Imprecision Logic (`CONVERGENT_PRIOR_ART`):** Marco Campion, Mila
  Dalla Preda, Roberto Giacobazzi & Caterina Urban (POPL 2026, *A Logic for the Imprecision of
  Abstract Interpretations*, `DOI:10.1145/3776707`, `hal-05402142`).
- **ExactNumerics Lean 4 Contribution (Cross-Field Bridge #4):** Constructs the exact total signed
  `binary32` rank-to-real embedding `b32Val : ℤ → ℝ` (faithful to every `Binary32.FiniteWord` on
  `[-maxFiniteRank, +maxFiniteRank]`), proves `StrictMono b32Val` and the exact floor-rank Galois
  adjunction `GaloisConnection b32Val b32FloorRank`, instantiates `MonotoneCycleCertificate`'s
  zero-imprecision closure and finite-step box dichotomy for arbitrary monotone 2-variable
  constraints `x_dst ≤ f_k (x_src)` over `binary32` boxes, and exhibits a concrete 2-variable
  normal-`binary32` DBM witness around `1.0` that is **strictly feasible over `ℝ`** (positive cycle
  sum `+2⁻²⁴ > 0`) yet **infeasible over `binary32`**, refuted in 3 relaxation steps!

## Main Declarations
1. **Section 1 — Total Signed `binary32` Rank Embedding & Floor-Rank Galois Adjunction:**
   - `maxFiniteRank`, `signedRank`, `b32PosVal`, `b32Val`, `b32FloorRank`
   - `b32Val_eq_realValue_pos`, `b32Val_eq_realValue_neg`, `b32Val_signedRank_eq_realValue`,
     `b32Val_mem_finiteWords_of_abs_le`
   - `b32Val_zero`, `b32Val_neg`, `b32PosVal_strictMono`, `b32Val_strictMono`
   - `b32_galoisConnection`, `b32FloorRank_b32Val`, `b32FloorRank_eq_of_bracket`,
     `b32FloorRank_lt_iff`
2. **Section 2 — Zero-Imprecision `binary32` Monotone Relational Abstract Domain:**
   - `b32EdgeList`, `B32RealFeasible`, `B32FiniteWordFeasible`
   - `binary32_galois_zero_imprecision_iff`, `binary32_real_feasible_iff_rank_feasible`,
     `binary32_finiteWord_feasible_iff_rank_feasible`, `binary32_greatest_real_iff_greatest_rank`,
     `binary32_infeasible_iff_exists_replay_below_lo`, `binary32_monotone_box_dichotomy_complete`
3. **Section 3 — Concrete Non-Vacuous Separation Witness (`ℝ`-Feasible, `binary32`-Infeasible):**
   - `oneRank`, `oneNextRank`, `b32Val_oneRank`, `b32Val_oneNextRank`
   - `binary32_rounding_infeasible_real_feasible_witness`

Extent: pure `NO DATA` / `law` (arbitrary variable count `n`, constraint count `K`, arbitrary
monotone real transfer functions `f : Fin K → ℝ → ℝ`, and symbolic IEEE-754 `binary32` format
constants; zero stored weights or empirical fixtures).
-/

set_option autoImplicit false

namespace ExactNumerics.DBM.Binary32MonotoneAbstractDomain

open scoped BigOperators
open VerificationKernel.Kernel
open VerificationKernel.Kernel.Binary32
open ExactNumerics.Policy.MonotonePolicyLattice
open ExactNumerics.DBM.BoxDichotomy
open ExactNumerics.DBM.GaloisRankTransfer

/-! ## Section 1: Signed `binary32` Rank Embedding & Floor-Rank Galois Adjunction -/

section SignedBinary32Galois

/-- Largest finite unsigned `binary32` magnitude rank (`0x7f7fffff = 0x7f800000 - 1`). -/
def maxFiniteRank : ℕ := 0x7f7fffff

/-- Total count of finite nonnegative `binary32` magnitude ranks (`0x7f800000`). -/
def finiteRankCount : ℕ := 0x7f800000

theorem maxFiniteRank_lt_count : maxFiniteRank < finiteRankCount := by
  decide

/-- Signed integer rank of a finite `binary32` word (`±0` both map to `0`). -/
def signedRank (w : FiniteWord) : ℤ :=
  if w.1 then -(w.2.val : ℤ) else (w.2.val : ℤ)

theorem abs_signedRank_le_maxFiniteRank (w : FiniteWord) :
    |signedRank w| ≤ (maxFiniteRank : ℤ) := by
  unfold signedRank maxFiniteRank
  have hlt : w.2.val < 0x7f800000 := w.2.isLt
  cases w.1 <;> simp <;> omega

/-- Nonnegative `binary32` rank-to-real embedding, matching `Binary32.realValue (false, ⟨n, _⟩)`
identically on all finite ranks `n < 0x7f800000` and extending linearly with slope `1` above
`maxFiniteRank`. -/
noncomputable def b32PosVal (n : ℕ) : ℝ :=
  if h : n < 0x7f800000 then
    Binary32.realValue (false, ⟨n, h⟩)
  else
    Binary32.realValue (false, ⟨maxFiniteRank, maxFiniteRank_lt_count⟩) +
      ((n - maxFiniteRank : ℕ) : ℝ)

theorem b32PosVal_eq_realValue {n : ℕ} (h : n < 0x7f800000) :
    b32PosVal n = Binary32.realValue (false, ⟨n, h⟩) := by
  simp [b32PosVal, h]

theorem b32PosVal_zero : b32PosVal 0 = 0 := by
  rw [b32PosVal_eq_realValue (by decide)]
  exact Binary32.realValue_zeroWord

theorem b32PosVal_nonneg (n : ℕ) : 0 ≤ b32PosVal n := by
  unfold b32PosVal
  split_ifs with h
  · exact Binary32.positive_value_nonneg ⟨n, h⟩
  · exact add_nonneg (Binary32.positive_value_nonneg _) (Nat.cast_nonneg _)

/-- `b32PosVal` is strictly increasing on all of `ℕ`. -/
theorem b32PosVal_strictMono : StrictMono b32PosVal := by
  intro m n hmn
  unfold b32PosVal
  split_ifs with hm hn hn
  · exact Binary32.positive_value_strict (show (⟨m, hm⟩ : Fin 0x7f800000) < ⟨n, hn⟩ from hmn)
  · have hm_le : (⟨m, hm⟩ : Fin 0x7f800000) ≤ ⟨maxFiniteRank, maxFiniteRank_lt_count⟩ := by
      change m ≤ 0x7f7fffff
      omega
    have hval_le : Binary32.realValue (false, ⟨m, hm⟩) ≤
        Binary32.realValue (false, ⟨maxFiniteRank, maxFiniteRank_lt_count⟩) :=
      Binary32.positive_value_strict.monotone hm_le
    have hpos : (0 : ℝ) < ((n - maxFiniteRank : ℕ) : ℝ) := by
      have : 0 < n - maxFiniteRank := by unfold maxFiniteRank; omega
      exact_mod_cast this
    linarith
  · exfalso; omega
  · have hlt : m - maxFiniteRank < n - maxFiniteRank := by unfold maxFiniteRank; omega
    have hcast : ((m - maxFiniteRank : ℕ) : ℝ) < ((n - maxFiniteRank : ℕ) : ℝ) := by
      exact_mod_cast hlt
    linarith

theorem b32PosVal_pos_of_pos {n : ℕ} (hn : 0 < n) : 0 < b32PosVal n := by
  rw [← b32PosVal_zero]
  exact b32PosVal_strictMono hn

/-- Total signed `binary32` rank-to-real embedding `b32Val : ℤ → ℝ`.
Exact on every finite `binary32` word (`|z| ≤ maxFiniteRank`) and strictly increasing on `ℤ`. -/
noncomputable def b32Val (z : ℤ) : ℝ :=
  if 0 ≤ z then b32PosVal z.toNat else -b32PosVal (-z).toNat

@[simp] theorem b32Val_zero : b32Val 0 = 0 := by
  simp [b32Val, b32PosVal_zero]

theorem b32Val_of_nonneg {z : ℤ} (hz : 0 ≤ z) : b32Val z = b32PosVal z.toNat := by
  simp [b32Val, hz]

theorem b32Val_of_neg {z : ℤ} (hz : z < 0) : b32Val z = -b32PosVal (-z).toNat := by
  simp [b32Val, not_le.mpr hz]

theorem b32Val_neg (z : ℤ) : b32Val (-z) = -b32Val z := by
  rcases lt_trichotomy z 0 with hlt | rfl | hgt
  · have hpos : 0 ≤ -z := by omega
    rw [b32Val_of_nonneg hpos, b32Val_of_neg hlt, neg_neg]
  · simp [b32Val_zero]
  · have hneg : -z < 0 := by omega
    have hnn : 0 ≤ z := by omega
    rw [b32Val_of_neg hneg, b32Val_of_nonneg hnn, neg_neg]

/-- **Exact Faithfulness on Nonnegative Finite `binary32` Ranks:**
for every `0 ≤ z ≤ maxFiniteRank`, `b32Val z` equals `Binary32.realValue (false, ⟨z.toNat, _⟩)`. -/
theorem b32Val_eq_realValue_pos {z : ℤ} (hz0 : 0 ≤ z) (hzm : z ≤ (maxFiniteRank : ℤ)) :
    b32Val z = Binary32.realValue (false, ⟨z.toNat, by
      have h1 : z ≤ (0x7f7fffff : ℕ) := hzm
      omega⟩) := by
  rw [b32Val_of_nonneg hz0, b32PosVal_eq_realValue]

/-- **Exact Faithfulness on Nonpositive Finite `binary32` Ranks:**
for every `-maxFiniteRank ≤ z ≤ 0`, `b32Val z` equals `Binary32.realValue (true, ⟨(-z).toNat, _⟩)`. -/
theorem b32Val_eq_realValue_neg {z : ℤ} (hzm : -(maxFiniteRank : ℤ) ≤ z) (hz0 : z ≤ 0) :
    b32Val z = Binary32.realValue (true, ⟨(-z).toNat, by
      have h1 : -((0x7f7fffff : ℕ) : ℤ) ≤ z := hzm
      omega⟩) := by
  rcases eq_or_lt_of_le hz0 with rfl | hlt
  · rw [b32Val_zero, Binary32.negative_value]
    have h0 : Binary32.realValue (false, ⟨(-0 : ℤ).toNat, by decide⟩) = 0 :=
      Binary32.realValue_zeroWord
    linarith
  · rw [b32Val_of_neg hlt, b32PosVal_eq_realValue, Binary32.negative_value]

/-- **Exact Faithfulness on Every `Binary32.FiniteWord`:**
`b32Val (signedRank w) = Binary32.realValue w` for all `2 * 0x7f800000` finite `binary32` words
(including signed zeros, subnormals, normal binades, and `±maxWord`). -/
theorem b32Val_signedRank_eq_realValue (w : FiniteWord) :
    b32Val (signedRank w) = Binary32.realValue w := by
  obtain ⟨sign, i⟩ := w
  have hi : i.val ≤ maxFiniteRank := by
    unfold maxFiniteRank
    have := i.isLt
    omega
  cases sign with
  | false =>
      have hsr : signedRank (false, i) = (i.val : ℤ) := rfl
      rw [hsr, b32Val_eq_realValue_pos (Int.natCast_nonneg i.val) (Int.ofNat_le.mpr hi)]
      congr 1
  | true =>
      have hsr : signedRank (true, i) = -(i.val : ℤ) := rfl
      rw [hsr, b32Val_eq_realValue_neg (by omega) (by omega)]
      congr 1
      refine Prod.ext rfl (Fin.ext ?_)
      simp

/-- Every rank `z` inside `[-maxFiniteRank, +maxFiniteRank]` decodes to a genuine `FiniteWord`. -/
theorem b32Val_mem_finiteWords_of_abs_le {z : ℤ} (hz : |z| ≤ (maxFiniteRank : ℤ)) :
    ∃ w : FiniteWord, b32Val z = Binary32.realValue w ∧ signedRank w = z := by
  rcases le_or_gt 0 z with hnn | hneg
  · have hle : z ≤ (maxFiniteRank : ℤ) := by rwa [abs_of_nonneg hnn] at hz
    refine ⟨(false, ⟨z.toNat, by unfold maxFiniteRank at hle; omega⟩), ?_, ?_⟩
    · exact b32Val_eq_realValue_pos hnn hle
    · unfold signedRank; simp [Int.toNat_of_nonneg hnn]
  · have hle : -(maxFiniteRank : ℤ) ≤ z := by
      rw [abs_of_neg hneg] at hz
      omega
    refine ⟨(true, ⟨(-z).toNat, by unfold maxFiniteRank at hle; omega⟩), ?_, ?_⟩
    · exact b32Val_eq_realValue_neg hle hneg.le
    · unfold signedRank; simp; omega

/-- **Global Strict Monotonicity of `b32Val` on `ℤ`:** -/
theorem b32Val_strictMono : StrictMono b32Val := by
  intro a b hab
  rcases le_or_gt 0 a with ha | ha
  · have hb : 0 ≤ b := by omega
    rw [b32Val_of_nonneg ha, b32Val_of_nonneg hb]
    exact b32PosVal_strictMono (by omega)
  · rcases le_or_gt 0 b with hb | hb
    · rw [b32Val_of_neg ha, b32Val_of_nonneg hb]
      have h1 : 0 < b32PosVal (-a).toNat := b32PosVal_pos_of_pos (by omega)
      have h2 : 0 ≤ b32PosVal b.toNat := b32PosVal_nonneg _
      linarith
    · rw [b32Val_of_neg ha, b32Val_of_neg hb]
      have hlt : (-b).toNat < (-a).toNat := by omega
      linarith [b32PosVal_strictMono hlt]

theorem b32Val_unbounded_above (y : ℝ) : ∃ z : ℤ, y < b32Val z := by
  let k : ℕ := Nat.floor (max 0 y) + 1
  let n : ℕ := 0x7f800000 + k
  refine ⟨(n : ℤ), ?_⟩
  rw [b32Val_of_nonneg (Int.natCast_nonneg n), Int.toNat_natCast]
  have hge : ¬ n < 0x7f800000 := by dsimp [n]; omega
  unfold b32PosVal
  rw [dif_neg hge]
  have hmax_nn : 0 ≤ Binary32.realValue (false, ⟨maxFiniteRank, maxFiniteRank_lt_count⟩) :=
    Binary32.positive_value_nonneg _
  have hk_lt : max 0 y < (k : ℝ) := by
    dsimp [k]
    push_cast
    exact Nat.lt_floor_add_one (max 0 y)
  have hdiff : k ≤ n - maxFiniteRank := by
    dsimp [n]
    unfold maxFiniteRank
    omega
  have hdiff_r : (k : ℝ) ≤ ((n - maxFiniteRank : ℕ) : ℝ) := by exact_mod_cast hdiff
  linarith [le_max_right (0 : ℝ) y]

theorem b32Val_unbounded_below (y : ℝ) : ∃ z : ℤ, b32Val z ≤ y := by
  obtain ⟨u, hu⟩ := b32Val_unbounded_above (-y)
  refine ⟨-u, ?_⟩
  rw [b32Val_neg]
  linarith

/-- Every real number `y : ℝ` has a unique greatest integer rank `r` with `b32Val r ≤ y`. -/
theorem exists_greatest_rank_le (y : ℝ) :
    ∃ r : ℤ, b32Val r ≤ y ∧ ∀ z : ℤ, b32Val z ≤ y → z ≤ r := by
  obtain ⟨l, hl⟩ := b32Val_unbounded_below y
  obtain ⟨u, hu⟩ := b32Val_unbounded_above y
  have hbdd : ∃ ub : ℤ, ∀ z : ℤ, b32Val z ≤ y → z ≤ ub := by
    refine ⟨u, fun z hz => ?_⟩
    by_contra hgt
    have hlt : u < z := not_le.mp hgt
    linarith [b32Val_strictMono hlt]
  exact Int.exists_greatest_of_bdd hbdd ⟨l, hl⟩

/-- **Exact `binary32` Floor-Rank Right Adjoint (`b32FloorRank : ℝ → ℤ`):**
maps any real `y` to the unique greatest rank `r : ℤ` satisfying `b32Val r ≤ y`. -/
noncomputable def b32FloorRank (y : ℝ) : ℤ :=
  Classical.choose (exists_greatest_rank_le y)

theorem b32FloorRank_spec (y : ℝ) :
    b32Val (b32FloorRank y) ≤ y ∧ ∀ z : ℤ, b32Val z ≤ y → z ≤ b32FloorRank y :=
  Classical.choose_spec (exists_greatest_rank_le y)

/-- **Exact IEEE-754 `binary32` Galois Adjunction (`GaloisConnection b32Val b32FloorRank`):**
`b32Val z ≤ y ↔ z ≤ b32FloorRank y` for EVERY `z : ℤ` and EVERY `y : ℝ`. -/
theorem b32_galoisConnection : GaloisConnection b32Val b32FloorRank := by
  intro z y
  constructor
  · exact (b32FloorRank_spec y).2 z
  · intro h
    exact le_trans (b32Val_strictMono.monotone h) (b32FloorRank_spec y).1

/-- Galois insertion retraction: `b32FloorRank (b32Val z) = z` identically for every rank `z : ℤ`. -/
@[simp] theorem b32FloorRank_b32Val (z : ℤ) : b32FloorRank (b32Val z) = z := by
  apply le_antisymm
  · have h := (b32FloorRank_spec (b32Val z)).1
    exact b32Val_strictMono.le_iff_le.mp h
  · exact (b32_galoisConnection z (b32Val z)).mp le_rfl

/-- Exact bracketing rule for `b32FloorRank`: if `b32Val z ≤ y < b32Val (z + 1)`, then
`b32FloorRank y = z`. -/
theorem b32FloorRank_eq_of_bracket {z : ℤ} {y : ℝ}
    (hlo : b32Val z ≤ y) (hhi : y < b32Val (z + 1)) :
    b32FloorRank y = z := by
  have hge : z ≤ b32FloorRank y := (b32_galoisConnection z y).mp hlo
  have hlt : b32FloorRank y < z + 1 := by
    by_contra hnot
    have h1 : z + 1 ≤ b32FloorRank y := not_lt.mp hnot
    have h2 : b32Val (z + 1) ≤ y := (b32_galoisConnection (z + 1) y).mpr h1
    linarith
  omega

/-- Strict upper-bound equivalence: `b32FloorRank y < z ↔ y < b32Val z`. -/
theorem b32FloorRank_lt_iff (y : ℝ) (z : ℤ) :
    b32FloorRank y < z ↔ y < b32Val z := by
  rw [← not_le, ← not_le]
  exact not_congr (b32_galoisConnection z y).symm

end SignedBinary32Galois

/-! ## Section 2: Zero-Imprecision IEEE-754 `binary32` Monotone Relational Abstract Domain -/

section Binary32MonotoneDomain

/-- Compile a finite family of real monotone 2-variable constraints `x (dst k) ≤ f k (x (src k))`
into exact integer-rank `MonotonePolicyLattice.MonotoneEdge n` constraints via `b32_galoisConnection`. -/
noncomputable def b32EdgeList {n K : ℕ} (src dst : Fin K → Fin n)
    (f : Fin K → ℝ → ℝ) (hf : ∀ k : Fin K, Monotone (f k)) : List (MonotoneEdge n) :=
  galoisEdgeList b32_galoisConnection src dst f hf

/-- Exact real-valued feasibility of a `binary32` rank vector `r` inside box `[b32Val ∘ lo, b32Val ∘ hi]`
under real monotone constraints `b32Val (r (dst k)) ≤ f k (b32Val (r (src k)))`. -/
def B32RealFeasible {n K : ℕ} (src dst : Fin K → Fin n) (f : Fin K → ℝ → ℝ)
    (lo hi r : Fin n → ℤ) : Prop :=
  (∀ i : Fin n, b32Val (lo i) ≤ b32Val (r i)) ∧
  (∀ i : Fin n, b32Val (r i) ≤ b32Val (hi i)) ∧
  (∀ k : Fin K, b32Val (r (dst k)) ≤ f k (b32Val (r (src k))))

/-- Exact feasibility stated directly over `Binary32.FiniteWord` vectors `w : Fin n → FiniteWord`. -/
def B32FiniteWordFeasible {n K : ℕ} (src dst : Fin K → Fin n) (f : Fin K → ℝ → ℝ)
    (lo hi : Fin n → FiniteWord) (w : Fin n → FiniteWord) : Prop :=
  (∀ i : Fin n, Binary32.realValue (lo i) ≤ Binary32.realValue (w i)) ∧
  (∀ i : Fin n, Binary32.realValue (w i) ≤ Binary32.realValue (hi i)) ∧
  (∀ k : Fin K, Binary32.realValue (w (dst k)) ≤ f k (Binary32.realValue (w (src k))))

/-- **Zero-Imprecision IEEE-754 `binary32` Galois Equivalence (`binary32_galois_zero_imprecision_iff`):**
on every `binary32` rank vector `r`, the rank-domain constraint `r dst ≤ b32FloorRank (f (b32Val (r src)))`
has **ZERO abstraction imprecision** relative to the real constraint `b32Val (r dst) ≤ f (b32Val (r src))`. -/
theorem binary32_galois_zero_imprecision_iff {n : ℕ} (src dst : Fin n) (f : ℝ → ℝ)
    (r : Fin n → ℤ) :
    b32Val (r dst) ≤ f (b32Val (r src)) ↔ r dst ≤ b32FloorRank (f (b32Val (r src))) :=
  galois_zero_imprecision_iff b32_galoisConnection src dst f r

/-- **Exact `binary32` Real-to-Rank Feasibility Transfer (`binary32_real_feasible_iff_rank_feasible`):** -/
theorem binary32_real_feasible_iff_rank_feasible {n K : ℕ} (src dst : Fin K → Fin n)
    (f : Fin K → ℝ → ℝ) (hf : ∀ k : Fin K, Monotone (f k)) (lo hi r : Fin n → ℤ) :
    B32RealFeasible src dst f lo hi r ↔ Feasible (b32EdgeList src dst f hf) lo hi r :=
  galois_real_feasible_iff_lattice_feasible b32_galoisConnection b32Val_strictMono src dst f hf lo hi r

/-- **Exact `Binary32.FiniteWord` Existence Equivalence (`binary32_finiteWord_feasible_iff_rank_feasible`):**
for any finite-word box `[lo, hi]`, a finite `binary32` word solution `w : Fin n → FiniteWord` exists
**if and only if** the integer-rank lattice system `b32EdgeList` is feasible in `[signedRank ∘ lo, signedRank ∘ hi]`. -/
theorem binary32_finiteWord_feasible_iff_rank_feasible {n K : ℕ} (src dst : Fin K → Fin n)
    (f : Fin K → ℝ → ℝ) (hf : ∀ k : Fin K, Monotone (f k)) (lo hi : Fin n → FiniteWord) :
    (∃ w : Fin n → FiniteWord, B32FiniteWordFeasible src dst f lo hi w) ↔
      ∃ r : Fin n → ℤ, Feasible (b32EdgeList src dst f hf) (signedRank ∘ lo) (signedRank ∘ hi) r := by
  constructor
  · rintro ⟨w, hlo, hhi, hsat⟩
    refine ⟨signedRank ∘ w, (binary32_real_feasible_iff_rank_feasible src dst f hf _ _ _).mp ?_⟩
    refine ⟨fun i => ?_, fun i => ?_, fun k => ?_⟩
    · simpa only [Function.comp_apply, b32Val_signedRank_eq_realValue] using hlo i
    · simpa only [Function.comp_apply, b32Val_signedRank_eq_realValue] using hhi i
    · simpa only [Function.comp_apply, b32Val_signedRank_eq_realValue] using hsat k
  · rintro ⟨r, hr⟩
    have hreal := (binary32_real_feasible_iff_rank_feasible src dst f hf _ _ r).mpr hr
    have hmem : ∀ i : Fin n, ∃ w : FiniteWord, b32Val (r i) = Binary32.realValue w ∧ signedRank w = r i := by
      intro i
      have hlo_i : signedRank (lo i) ≤ r i := hr.1 i
      have hhi_i : r i ≤ signedRank (hi i) := hr.2.1 i
      have hlo_abs := abs_signedRank_le_maxFiniteRank (lo i)
      have hhi_abs := abs_signedRank_le_maxFiniteRank (hi i)
      have habs : |r i| ≤ (maxFiniteRank : ℤ) := by
        rw [abs_le] at hlo_abs hhi_abs ⊢
        omega
      exact b32Val_mem_finiteWords_of_abs_le habs
    choose w hw _ using hmem
    refine ⟨w, fun i => ?_, fun i => ?_, fun k => ?_⟩
    · rw [← hw i, ← b32Val_signedRank_eq_realValue (lo i)]
      exact hreal.1 i
    · rw [← hw i, ← b32Val_signedRank_eq_realValue (hi i)]
      exact hreal.2.1 i
    · rw [← hw (dst k), ← hw (src k)]
      exact hreal.2.2 k

/-- **Exact Greatest-Solution Transfer (`binary32_greatest_real_iff_greatest_rank`):**
`r*` pointwise maximizes `b32Val (r i)` among all real-feasible `binary32` rank vectors in `[lo, hi]`
**if and only if** `r*` is the greatest feasible lattice solution in `[lo, hi]`. -/
theorem binary32_greatest_real_iff_greatest_rank {n K : ℕ} (src dst : Fin K → Fin n)
    (f : Fin K → ℝ → ℝ) (hf : ∀ k : Fin K, Monotone (f k)) (lo hi r : Fin n → ℤ) :
    (B32RealFeasible src dst f lo hi r ∧
        ∀ y : Fin n → ℤ, B32RealFeasible src dst f lo hi y → ∀ i : Fin n, b32Val (y i) ≤ b32Val (r i)) ↔
      (Feasible (b32EdgeList src dst f hf) lo hi r ∧
        ∀ y : Fin n → ℤ, Feasible (b32EdgeList src dst f hf) lo hi y → LeVec y r) :=
  galois_greatest_real_iff_greatest_lattice b32_galoisConnection b32Val_strictMono src dst f hf lo hi r

/-- **Soundness & Completeness of Finite Replay Infeasibility Certificates (`binary32_infeasible_iff_exists_replay_below_lo`):**
no `binary32` solution exists in `[lo, hi]` **if and only if** there exists a finite relaxation trace
from `hi` using edges of `b32EdgeList` that pushes some channel strictly below `lo j`. -/
theorem binary32_infeasible_iff_exists_replay_below_lo {n K : ℕ} (src dst : Fin K → Fin n)
    (f : Fin K → ℝ → ℝ) (hf : ∀ k : Fin K, Monotone (f k)) (lo hi : Fin n → ℤ) :
    (¬ ∃ r : Fin n → ℤ, B32RealFeasible src dst f lo hi r) ↔
      ∃ trace : List (MonotoneEdge n),
        (∀ e ∈ trace, e ∈ b32EdgeList src dst f hf) ∧
        ∃ j : Fin n, replayTrace trace hi j < lo j := by
  have hiff : (∃ r : Fin n → ℤ, B32RealFeasible src dst f lo hi r) ↔
      ∃ r : Fin n → ℤ, Feasible (b32EdgeList src dst f hf) lo hi r :=
    exists_congr (fun r => binary32_real_feasible_iff_rank_feasible src dst f hf lo hi r)
  rw [not_congr hiff]
  exact infeasible_iff_exists_replay_below_lo (b32EdgeList src dst f hf) lo hi

/-- **Complete Finite-Step IEEE-754 `binary32` Monotone Box Dichotomy (`binary32_monotone_box_dichotomy_complete`):**
iterating `stepAll (b32EdgeList ...)` for deterministic horizon `K = boxPotential lo hi + 1` from `hi`
terminates with **ZERO abstraction imprecision** in either:
1. **`INFEASIBLE`:** some coordinate drops strictly below `lo j`, NO `binary32` solution exists in
   `[lo, hi]`, AND an explicit finite replay trace certifies infeasibility; OR
2. **`GREATEST`:** `r` is a fixed point in `[lo, hi]` that is the **unique pointwise-greatest**
   real-feasible `binary32` solution in `[lo, hi]`. -/
theorem binary32_monotone_box_dichotomy_complete {n K : ℕ} (src dst : Fin K → Fin n)
    (f : Fin K → ℝ → ℝ) (hf : ∀ k : Fin K, Monotone (f k)) (lo hi : Fin n → ℤ) :
    let E := b32EdgeList src dst f hf
    let r := ((stepAll E)^[boxPotential lo hi + 1]) hi
    ((∃ j : Fin n, r j < lo j) ∧
      (¬ ∃ x : Fin n → ℤ, B32RealFeasible src dst f lo hi x) ∧
      (∃ trace : List (MonotoneEdge n),
        (∀ e ∈ trace, e ∈ E) ∧ ∃ j : Fin n, replayTrace trace hi j < lo j)) ∨
    (LeVec lo r ∧ stepAll E r = r ∧ B32RealFeasible src dst f lo hi r ∧
      ∀ y : Fin n → ℤ, B32RealFeasible src dst f lo hi y → ∀ i : Fin n, b32Val (y i) ≤ b32Val (r i)) := by
  intro E r
  rcases box_dichotomy_complete E lo hi with ⟨hex, hno⟩ | ⟨hlo, hfix, hfeas, hmax⟩
  · left
    have hno_real : ¬ ∃ x : Fin n → ℤ, B32RealFeasible src dst f lo hi x := by
      rintro ⟨x, hx⟩
      exact hno ⟨x, (binary32_real_feasible_iff_rank_feasible src dst f hf lo hi x).mp hx⟩
    have hrep := (binary32_infeasible_iff_exists_replay_below_lo src dst f hf lo hi).mp hno_real
    exact ⟨hex, hno_real, hrep⟩
  · right
    have hgr := (binary32_greatest_real_iff_greatest_rank src dst f hf lo hi r).mpr ⟨hfeas, hmax⟩
    exact ⟨hlo, hfix, hgr.1, hgr.2⟩

/-- Direct decision equivalence corollary (specializing `galois_box_dichotomy_complete`). -/
theorem binary32_feasible_iff_iterate_ge_lo {n K : ℕ} (src dst : Fin K → Fin n)
    (f : Fin K → ℝ → ℝ) (hf : ∀ k : Fin K, Monotone (f k)) (lo hi : Fin n → ℤ) :
    (∃ r : Fin n → ℤ, B32RealFeasible src dst f lo hi r) ↔
      LeVec lo (((stepAll (b32EdgeList src dst f hf))^[boxPotential lo hi + 1]) hi) :=
  galois_box_dichotomy_complete b32_galoisConnection b32Val_strictMono src dst f hf lo hi

end Binary32MonotoneDomain

/-! ## Section 3: Concrete Non-Vacuous Separation Witness (`ℝ`-Feasible, `binary32`-Infeasible) -/

section RoundingSeparationWitness

/-- Normal `binary32` rank of `1.0` (`0x3f800000`). -/
def oneRank : ℤ := (0x3f800000 : ℕ)

/-- Immediate successor normal `binary32` rank `1.0 + 2⁻²³` (`0x3f800001`). -/
def oneNextRank : ℤ := (0x3f800001 : ℕ)

/-- Concrete `FiniteWord` for `1.0`. -/
def oneFiniteWord : FiniteWord := (false, ⟨0x3f800000, by decide⟩)

/-- Concrete `FiniteWord` for `1.0 + 2⁻²³`. -/
def oneNextFiniteWord : FiniteWord := (false, ⟨0x3f800001, by decide⟩)

theorem oneNextRank_eq_succ : oneNextRank = oneRank + 1 := by
  unfold oneNextRank oneRank
  norm_num

theorem b32Val_oneRank : b32Val oneRank = 1 := by
  have h1 : b32Val oneRank = Binary32.realValue oneFiniteWord := by
    simpa [oneRank, oneFiniteWord, signedRank] using b32Val_signedRank_eq_realValue oneFiniteWord
  rw [h1]
  have ht : Binary32.wordTicks oneFiniteWord = (2 ^ 149 : ℤ) := by decide
  rw [Binary32.realValue, ht]
  norm_num

theorem b32Val_oneNextRank : b32Val oneNextRank = 1 + (2 : ℝ) ^ (-23 : ℤ) := by
  have h1 : b32Val oneNextRank = Binary32.realValue oneNextFiniteWord := by
    simpa [oneNextRank, oneNextFiniteWord, signedRank] using
      b32Val_signedRank_eq_realValue oneNextFiniteWord
  rw [h1]
  have ht : Binary32.wordTicks oneNextFiniteWord = ((2 ^ 23 + 1 : ℕ) * 2 ^ 126 : ℤ) := by decide
  rw [Binary32.realValue, ht]
  norm_num

/-- **Concrete Non-Vacuous Separation Witness (`binary32_rounding_infeasible_real_feasible_witness`):**
Consider the 2-variable monotone DBM system on the normal `binary32` box `[1.0, 1.0 + 2⁻²³]²`:
- Edge 0 (`0 → 1`): `x₁ ≤ x₀ + (3 / 4) * 2⁻²³`
- Edge 1 (`1 → 0`): `x₀ ≤ x₁ - (1 / 4) * 2⁻²³`

This system simultaneously:
1. Has **strictly positive real cycle sum** `(+3/4 - 1/4) * 2⁻²³ = +2⁻²⁴ > 0` AND admits an explicit
   **strict interior real solution** `x* = (1, 1 + (1 / 2) * 2⁻²³) ∈ [1, 1 + 2⁻²³]²` (so real and
   outward-rounded floating-point DBMs both report FEASIBLE);
2. Has **ZERO `binary32` solutions** (`¬ ∃ r, B32RealFeasible ...` and
   `¬ ∃ w : Fin 2 → FiniteWord, B32FiniteWordFeasible ...`);
3. Is refuted by an **explicit 3-edge finite replay certificate** `[e₁, e₀, e₁]` pushing channel `0`
   strictly below `lo 0 = oneRank`! -/
theorem binary32_rounding_infeasible_real_feasible_witness :
    let src : Fin 2 → Fin 2 := ![0, 1]
    let dst : Fin 2 → Fin 2 := ![1, 0]
    let ulp : ℝ := (2 : ℝ) ^ (-23 : ℤ)
    let f : Fin 2 → ℝ → ℝ := ![fun u => u + (3 / 4 : ℝ) * ulp, fun u => u - (1 / 4 : ℝ) * ulp]
    let hf : ∀ k : Fin 2, Monotone (f k) := by
      intro k u v huv
      fin_cases k <;> dsimp [f] <;> linarith
    let lo : Fin 2 → ℤ := ![oneRank, oneRank]
    let hi : Fin 2 → ℤ := ![oneNextRank, oneNextRank]
    let loW : Fin 2 → FiniteWord := ![oneFiniteWord, oneFiniteWord]
    let hiW : Fin 2 → FiniteWord := ![oneNextFiniteWord, oneNextFiniteWord]
    let E := b32EdgeList src dst f hf
    -- (1) Strictly feasible over ℝ inside the exact same box `[1, 1 + 2⁻²³]²`
    (∃ x : Fin 2 → ℝ,
      (∀ i : Fin 2, b32Val (lo i) ≤ x i ∧ x i ≤ b32Val (hi i)) ∧
      (∀ k : Fin 2, x (dst k) < f k (x (src k)))) ∧
    -- (2) ZERO IEEE-754 `binary32` solutions (both rank form and `FiniteWord` form)
    (¬ ∃ r : Fin 2 → ℤ, B32RealFeasible src dst f lo hi r) ∧
    (¬ ∃ w : Fin 2 → FiniteWord, B32FiniteWordFeasible src dst f loW hiW w) ∧
    -- (3) Explicit 3-edge finite replay witness certifying infeasibility
    (∃ trace : List (MonotoneEdge 2),
      trace.length = 3 ∧
      (∀ e ∈ trace, e ∈ E) ∧
      replayTrace trace hi 0 < lo 0) := by
  intro src dst ulp f hf lo hi loW hiW E
  have hulp_pos : 0 < ulp := by dsimp [ulp]; positivity
  -- Exact floor-rank evaluations at `oneRank` and `oneNextRank`
  have hcap0_at_one : b32FloorRank (f 0 (b32Val oneRank)) = oneRank := by
    apply b32FloorRank_eq_of_bracket
    · dsimp [f]; rw [b32Val_oneRank]; linarith
    · dsimp [f]; rw [← oneNextRank_eq_succ, b32Val_oneRank, b32Val_oneNextRank]
      change 1 + (3 / 4 : ℝ) * ulp < 1 + ulp
      linarith
  have hcap1_at_next : b32FloorRank (f 1 (b32Val oneNextRank)) = oneRank := by
    apply b32FloorRank_eq_of_bracket
    · dsimp [f]; rw [b32Val_oneRank, b32Val_oneNextRank]
      change 1 ≤ 1 + ulp - (1 / 4 : ℝ) * ulp
      linarith
    · dsimp [f]; rw [← oneNextRank_eq_succ, b32Val_oneNextRank]
      change 1 + ulp - (1 / 4 : ℝ) * ulp < 1 + ulp
      linarith
  have hcap1_at_one_lt : b32FloorRank (f 1 (b32Val oneRank)) < oneRank := by
    rw [b32FloorRank_lt_iff]
    dsimp [f]; rw [b32Val_oneRank]; linarith
  -- Explicit edges e₀, e₁ ∈ E
  let e0 : MonotoneEdge 2 :=
    ⟨0, 1, fun z => b32FloorRank (f 0 (b32Val z)), galois_cap_monotone b32_galoisConnection (hf 0)⟩
  let e1 : MonotoneEdge 2 :=
    ⟨1, 0, fun z => b32FloorRank (f 1 (b32Val z)), galois_cap_monotone b32_galoisConnection (hf 1)⟩
  have he0_mem : e0 ∈ E := by
    dsimp [E, b32EdgeList, galoisEdgeList]
    exact List.mem_map.mpr ⟨(0 : Fin 2), List.mem_finRange 0, rfl⟩
  have he1_mem : e1 ∈ E := by
    dsimp [E, b32EdgeList, galoisEdgeList]
    exact List.mem_map.mpr ⟨(1 : Fin 2), List.mem_finRange 1, rfl⟩
  -- Explicit 3-step replay trace `[e1, e0, e1]`
  let tr : List (MonotoneEdge 2) := [e1, e0, e1]
  have htr_sub : ∀ e ∈ tr, e ∈ E := by
    intro e he
    simp only [tr, List.mem_cons, List.not_mem_nil, or_false] at he
    rcases he with rfl | rfl | rfl <;> assumption
  have hstep1 : relaxEdge e1 hi = ![oneRank, oneNextRank] := by
    funext i
    fin_cases i
    · change min oneNextRank (b32FloorRank (f 1 (b32Val oneNextRank))) = oneRank
      rw [hcap1_at_next, oneNextRank_eq_succ]
      exact min_eq_right (by omega)
    · rfl
  have hstep2 : relaxEdge e0 ![oneRank, oneNextRank] = ![oneRank, oneRank] := by
    funext i
    fin_cases i
    · rfl
    · change min oneNextRank (b32FloorRank (f 0 (b32Val oneRank))) = oneRank
      rw [hcap0_at_one, oneNextRank_eq_succ]
      exact min_eq_right (by omega)
  have hstep3_lt : replayTrace tr hi 0 < lo 0 := by
    change relaxEdge e1 (relaxEdge e0 (relaxEdge e1 hi)) 0 < oneRank
    rw [hstep1, hstep2]
    change min oneRank (b32FloorRank (f 1 (b32Val oneRank))) < oneRank
    exact lt_of_le_of_lt (min_le_right _ _) hcap1_at_one_lt
  -- (2) Derive both infeasibilities from the 3-step replay certificate
  have hno_rank : ¬ ∃ r : Fin 2 → ℤ, B32RealFeasible src dst f lo hi r :=
    (binary32_infeasible_iff_exists_replay_below_lo src dst f hf lo hi).mpr ⟨tr, htr_sub, 0, hstep3_lt⟩
  have hno_word : ¬ ∃ w : Fin 2 → FiniteWord, B32FiniteWordFeasible src dst f loW hiW w := by
    rw [binary32_finiteWord_feasible_iff_rank_feasible src dst f hf loW hiW]
    have hlo_eq : signedRank ∘ loW = lo := by
      funext i; fin_cases i <;> rfl
    have hhi_eq : signedRank ∘ hiW = hi := by
      funext i; fin_cases i <;> rfl
    rw [hlo_eq, hhi_eq]
    rintro ⟨r, hr⟩
    exact hno_rank ⟨r, (binary32_real_feasible_iff_rank_feasible src dst f hf lo hi r).mpr hr⟩
  -- (1) Explicit strict interior real solution `x* = (1, 1 + (1/2) * ulp)`
  have hreal_sat : ∃ x : Fin 2 → ℝ,
      (∀ i : Fin 2, b32Val (lo i) ≤ x i ∧ x i ≤ b32Val (hi i)) ∧
      (∀ k : Fin 2, x (dst k) < f k (x (src k))) := by
    refine ⟨![1, 1 + (1 / 2 : ℝ) * ulp], ?_, ?_⟩
    · intro i
      fin_cases i
      · change b32Val oneRank ≤ 1 ∧ 1 ≤ b32Val oneNextRank
        rw [b32Val_oneRank, b32Val_oneNextRank]
        change 1 ≤ 1 ∧ 1 ≤ 1 + ulp
        exact ⟨le_rfl, by linarith⟩
      · change b32Val oneRank ≤ 1 + (1 / 2 : ℝ) * ulp ∧ 1 + (1 / 2 : ℝ) * ulp ≤ b32Val oneNextRank
        rw [b32Val_oneRank, b32Val_oneNextRank]
        change 1 ≤ 1 + (1 / 2 : ℝ) * ulp ∧ 1 + (1 / 2 : ℝ) * ulp ≤ 1 + ulp
        exact ⟨by linarith, by linarith⟩
    · intro k
      fin_cases k
      · change 1 + (1 / 2 : ℝ) * ulp < 1 + (3 / 4 : ℝ) * ulp
        linarith
      · change 1 < (1 + (1 / 2 : ℝ) * ulp) - (1 / 4 : ℝ) * ulp
        linarith
  exact ⟨hreal_sat, hno_rank, hno_word, ⟨tr, rfl, htr_sub, hstep3_lt⟩⟩

end RoundingSeparationWitness

end ExactNumerics.DBM.Binary32MonotoneAbstractDomain
