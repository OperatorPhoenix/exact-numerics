import Mathlib
import VerificationKernel.Kernel.Numerics.Binary32Rank
import VerificationKernel.Kernel.Numerics.RoundedTreeError

/-!
# Exact Reduction-Tree Interval Sharpness & Native IEEE-754 `Binary32` Hardware-Flip Witnesses

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) strengthening `VerificationKernel.Kernel.Numerics.RoundedTreeError` (`SumTree`) in
two strictly new directions:

1. **Zero-Relaxation-Gap Recursive Interval Enclosure on `SumTree ℝ`:**
   - `DeltaTree`, `ValidDelta`, `evalDelta`, `treeLo`, `treeHi`, `weightedAbsSum`.
   - `evalDelta_mem_treeInterval`, `exists_validDelta_eq_treeLo`, `exists_validDelta_eq_treeHi`:
     every relative-error perturbation stays in `[treeLo u T, treeHi u T]`, and BOTH endpoints are
     constructively attained by valid `DeltaTree`s (`0` relaxation gap).
   - `all_delta_pos_iff_treeLo_pos`, `competing_trees_winner_iff`, `all_trees_hardware_invariant_iff`:
     necessary-and-sufficient decision invariance across any finite family of reduction schedules.
   - `perLeaf_envelope_le_treeLo` & `early_vs_delayed_cancellation_separation`: proves `treeLo`
     strictly sharpens conservative per-leaf error envelopes and separates early vs. delayed
     cancellation schedules.
2. **Unconditional Native IEEE-754 `Binary32.project` Hardware-Flip Witnesses:**
   - `binary32_parenthesization_sign_flip`: on `flAdd32 x y := Binary32.project (x + y)`, the exact
     same 5 `binary32` leaves `[2²⁴, 1/2, 1/2, -2²⁴, -1/4]` (exact sum `+3/4 > 0`) evaluate to
     `+3/4 > 0` under grouped reduction and `-1/4 < 0` under left-to-right reduction.
   - `binary32_fma_toggle_argmax_flip`: for `a = 1 + 2⁻²³`, `b = 1 - 2⁻²³`, `c = -1`, `L2 = -2⁻⁴⁷`,
     exact arithmetic and fused `Binary32.project (a * b + c)` both rank `L1 < L2`, whereas unfused
     `Binary32.project (Binary32.project (a * b) + c) = 0 > L2` flips the argmax winner to `L1`.
-/

set_option autoImplicit false

namespace ExactNumerics.IEEE754.ReductionTreeHardwareInvariance

open VerificationKernel.Kernel
open VerificationKernel.Kernel.Binary32
open VerificationKernel.Foundations.Numerics.FloatCancellationFlipLaw

noncomputable section

/-! ## Section 1: Exact Recursive Interval Enclosure & Zero-Gap Attainment on `SumTree ℝ` -/

/-- Tree-aligned relative-error assignment: one rounding perturbation `d` per internal add node. -/
inductive DeltaTree
  | leaf : DeltaTree
  | node (d : ℝ) (l r : DeltaTree) : DeltaTree

/-- Per-leaf depth-weighted magnitude sum `∑_{leaf i} (1 + u)^{d_i} * |x_i|`. -/
def weightedAbsSum (u : ℝ) : SumTree ℝ → ℝ
  | .leaf a => |a|
  | .add l r => (1 + u) * (weightedAbsSum u l + weightedAbsSum u r)

/-- Validity predicate for a relative-error assignment `|d_v| ≤ u` matching `SumTree` shape `T`. -/
def ValidDelta (u : ℝ) : SumTree ℝ → DeltaTree → Prop
  | .leaf _, .leaf => True
  | .add l r, .node d dl dr => |d| ≤ u ∧ ValidDelta u l dl ∧ ValidDelta u r dr
  | _, _ => False

/-- Rounded evaluation of a `SumTree ℝ` under nodewise relative-error perturbations `δ`. -/
def evalDelta : SumTree ℝ → DeltaTree → ℝ
  | .leaf a, _ => a
  | .add l r, .node d dl dr => (evalDelta l dl + evalDelta r dr) * (1 + d)
  | .add l r, .leaf => l.exactSum + r.exactSum

/-- Exact worst-case lower endpoint attained over all `|d_v| ≤ u` on `T`. -/
def treeLo (u : ℝ) : SumTree ℝ → ℝ
  | .leaf a => a
  | .add l r =>
      let s := treeLo u l + treeLo u r
      s - u * |s|

/-- Exact worst-case upper endpoint attained over all `|d_v| ≤ u` on `T`. -/
def treeHi (u : ℝ) : SumTree ℝ → ℝ
  | .leaf a => a
  | .add l r =>
      let s := treeHi u l + treeHi u r
      s + u * |s|

lemma weightedAbsSum_nonneg {u : ℝ} (hu : 0 ≤ u) (T : SumTree ℝ) :
    0 ≤ weightedAbsSum u T := by
  induction T with
  | leaf a => exact abs_nonneg a
  | add l r ihl ihr => exact mul_nonneg (by linarith) (add_nonneg ihl ihr)

theorem abs_evalDelta_le_weightedAbsSum {u : ℝ} (hu : 0 ≤ u)
    (T : SumTree ℝ) (δ : DeltaTree) (hδ : ValidDelta u T δ) :
    |evalDelta T δ| ≤ weightedAbsSum u T := by
  induction T generalizing δ with
  | leaf a => cases δ <;> simp [evalDelta, weightedAbsSum]
  | add l r ihl ihr =>
      cases δ with
      | leaf => exact False.elim hδ
      | node d dl dr =>
          rcases hδ with ⟨hd, hdl, hdr⟩
          have hl := ihl dl hdl
          have hr := ihr dr hdr
          simp only [evalDelta, weightedAbsSum, abs_mul]
          have h1d : |1 + d| ≤ 1 + u := by
            have h1 : |1 + d| ≤ |1| + |d| := abs_add_le 1 d
            simp only [abs_one] at h1
            linarith
          have hsum : |evalDelta l dl + evalDelta r dr| ≤
              weightedAbsSum u l + weightedAbsSum u r :=
            (abs_add_le _ _).trans (add_le_add hl hr)
          have hpos : 0 ≤ weightedAbsSum u l + weightedAbsSum u r :=
            add_nonneg (weightedAbsSum_nonneg hu l) (weightedAbsSum_nonneg hu r)
          calc |evalDelta l dl + evalDelta r dr| * |1 + d|
              ≤ (weightedAbsSum u l + weightedAbsSum u r) * (1 + u) :=
                mul_le_mul hsum h1d (abs_nonneg _) hpos
            _ = (1 + u) * (weightedAbsSum u l + weightedAbsSum u r) := mul_comm _ _

theorem abs_evalDelta_sub_exactSum_le {u : ℝ} (hu : 0 ≤ u)
    (T : SumTree ℝ) (δ : DeltaTree) (hδ : ValidDelta u T δ) :
    |evalDelta T δ - T.exactSum| ≤ weightedAbsSum u T - T.absSum := by
  induction T generalizing δ with
  | leaf a => cases δ <;> simp [evalDelta, SumTree.exactSum, weightedAbsSum, SumTree.absSum]
  | add l r ihl ihr =>
      cases δ with
      | leaf => exact False.elim hδ
      | node d dl dr =>
          rcases hδ with ⟨hd, hdl, hdr⟩
          have hl_err := ihl dl hdl
          have hr_err := ihr dr hdr
          have hl_mag := abs_evalDelta_le_weightedAbsSum hu l dl hdl
          have hr_mag := abs_evalDelta_le_weightedAbsSum hu r dr hdr
          simp only [evalDelta, SumTree.exactSum, weightedAbsSum, SumTree.absSum]
          have hrew : (evalDelta l dl + evalDelta r dr) * (1 + d) - (l.exactSum + r.exactSum) =
              ((evalDelta l dl - l.exactSum) + (evalDelta r dr - r.exactSum)) +
              (evalDelta l dl + evalDelta r dr) * d := by ring
          rw [hrew]
          have htri1 := abs_add_le
            ((evalDelta l dl - l.exactSum) + (evalDelta r dr - r.exactSum))
            ((evalDelta l dl + evalDelta r dr) * d)
          have htri2 := abs_add_le (evalDelta l dl - l.exactSum) (evalDelta r dr - r.exactSum)
          have hmag : |evalDelta l dl + evalDelta r dr| ≤
              weightedAbsSum u l + weightedAbsSum u r :=
            (abs_add_le _ _).trans (add_le_add hl_mag hr_mag)
          have hpos : 0 ≤ weightedAbsSum u l + weightedAbsSum u r :=
            add_nonneg (weightedAbsSum_nonneg hu l) (weightedAbsSum_nonneg hu r)
          have hprod : |(evalDelta l dl + evalDelta r dr) * d| ≤
              (weightedAbsSum u l + weightedAbsSum u r) * u := by
            rw [abs_mul]
            exact mul_le_mul hmag hd (abs_nonneg _) hpos
          have hrhs : (1 + u) * (weightedAbsSum u l + weightedAbsSum u r) -
              (l.absSum + r.absSum) =
              (weightedAbsSum u l - l.absSum) + (weightedAbsSum u r - r.absSum) +
              (weightedAbsSum u l + weightedAbsSum u r) * u := by ring
          linarith

/-- Soundness of the recursive interval enclosure `[treeLo u T, treeHi u T]`. -/
theorem evalDelta_mem_treeInterval {u : ℝ} (_hu0 : 0 ≤ u) (hu1 : u < 1)
    (T : SumTree ℝ) (δ : DeltaTree) (hδ : ValidDelta u T δ) :
    treeLo u T ≤ evalDelta T δ ∧ evalDelta T δ ≤ treeHi u T := by
  induction T generalizing δ with
  | leaf a => cases δ <;> simp [evalDelta, treeLo, treeHi]
  | add l r ihl ihr =>
      cases δ with
      | leaf => exact False.elim hδ
      | node d dl dr =>
          rcases hδ with ⟨hd, hdl, hdr⟩
          rcases ihl dl hdl with ⟨hlo_l, hhi_l⟩
          rcases ihr dr hdr with ⟨hlo_r, hhi_r⟩
          have hd_bounds := abs_le.mp hd
          have h1d_pos : 0 ≤ 1 + d := by linarith
          simp only [evalDelta, treeLo, treeHi]
          constructor
          · set A := treeLo u l + treeLo u r
            have hA : A ≤ evalDelta l dl + evalDelta r dr := add_le_add hlo_l hlo_r
            have hmul : A * (1 + d) ≤ (evalDelta l dl + evalDelta r dr) * (1 + d) :=
              mul_le_mul_of_nonneg_right hA h1d_pos
            have hAd : -(u * |A|) ≤ A * d := by
              have h1 : |A * d| ≤ |A| * u := by
                rw [abs_mul]; exact mul_le_mul_of_nonneg_left hd (abs_nonneg A)
              have h2 := (abs_le.mp h1).1
              linarith [mul_comm |A| u]
            linarith [show A * (1 + d) = A + A * d by ring]
          · set B := treeHi u l + treeHi u r
            have hB : evalDelta l dl + evalDelta r dr ≤ B := add_le_add hhi_l hhi_r
            have hmul : (evalDelta l dl + evalDelta r dr) * (1 + d) ≤ B * (1 + d) :=
              mul_le_mul_of_nonneg_right hB h1d_pos
            have hBd : B * d ≤ u * |B| := by
              have h1 : |B * d| ≤ |B| * u := by
                rw [abs_mul]; exact mul_le_mul_of_nonneg_left hd (abs_nonneg B)
              have h2 := (abs_le.mp h1).2
              linarith [mul_comm |B| u]
            linarith [show B * (1 + d) = B + B * d by ring]

/-- Constructive exact attainment of `treeLo u T` (zero relaxation gap). -/
theorem exists_validDelta_eq_treeLo {u : ℝ} (hu : 0 ≤ u) (T : SumTree ℝ) :
    ∃ δ : DeltaTree, ValidDelta u T δ ∧ evalDelta T δ = treeLo u T := by
  induction T with
  | leaf a => exact ⟨.leaf, trivial, rfl⟩
  | add l r ihl ihr =>
      rcases ihl with ⟨dl, hdl, hel⟩
      rcases ihr with ⟨dr, hdr, her⟩
      by_cases hs : 0 ≤ treeLo u l + treeLo u r
      · refine ⟨.node (-u) dl dr, ⟨by rw [abs_neg, abs_of_nonneg hu], hdl, hdr⟩, ?_⟩
        simp only [evalDelta, treeLo, hel, her]
        rw [abs_of_nonneg hs]; ring
      · push Not at hs
        refine ⟨.node u dl dr, ⟨by rw [abs_of_nonneg hu], hdl, hdr⟩, ?_⟩
        simp only [evalDelta, treeLo, hel, her]
        rw [abs_of_neg hs]; ring

/-- Constructive exact attainment of `treeHi u T` (zero relaxation gap). -/
theorem exists_validDelta_eq_treeHi {u : ℝ} (hu : 0 ≤ u) (T : SumTree ℝ) :
    ∃ δ : DeltaTree, ValidDelta u T δ ∧ evalDelta T δ = treeHi u T := by
  induction T with
  | leaf a => exact ⟨.leaf, trivial, rfl⟩
  | add l r ihl ihr =>
      rcases ihl with ⟨dl, hdl, hel⟩
      rcases ihr with ⟨dr, hdr, her⟩
      by_cases hs : 0 ≤ treeHi u l + treeHi u r
      · refine ⟨.node u dl dr, ⟨by rw [abs_of_nonneg hu], hdl, hdr⟩, ?_⟩
        simp only [evalDelta, treeHi, hel, her]
        rw [abs_of_nonneg hs]; ring
      · push Not at hs
        refine ⟨.node (-u) dl dr, ⟨by rw [abs_neg, abs_of_nonneg hu], hdl, hdr⟩, ?_⟩
        simp only [evalDelta, treeHi, hel, her]
        rw [abs_of_neg hs]; ring

/-- Zero-gap sign preservation biconditional for a fixed reduction tree `T`. -/
theorem all_delta_pos_iff_treeLo_pos {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u < 1)
    (T : SumTree ℝ) :
    (∀ δ : DeltaTree, ValidDelta u T δ → 0 < evalDelta T δ) ↔ 0 < treeLo u T := by
  constructor
  · intro hall
    rcases exists_validDelta_eq_treeLo hu0 T with ⟨δ, hδ, heq⟩
    rw [← heq]; exact hall δ hδ
  · intro hpos δ hδ
    linarith [(evalDelta_mem_treeInterval hu0 hu1 T δ hδ).1]

/-- Zero-gap competing-tree argmax preservation biconditional. -/
theorem competing_trees_winner_iff {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u < 1)
    (T₁ T₂ : SumTree ℝ) :
    (∀ δ₁ δ₂ : DeltaTree, ValidDelta u T₁ δ₁ → ValidDelta u T₂ δ₂ →
      evalDelta T₂ δ₂ < evalDelta T₁ δ₁) ↔
    treeHi u T₂ < treeLo u T₁ := by
  constructor
  · intro hall
    rcases exists_validDelta_eq_treeLo hu0 T₁ with ⟨δ₁, hδ₁, he₁⟩
    rcases exists_validDelta_eq_treeHi hu0 T₂ with ⟨δ₂, hδ₂, he₂⟩
    rw [← he₁, ← he₂]; exact hall δ₁ δ₂ hδ₁ hδ₂
  · intro hgap δ₁ δ₂ hδ₁ hδ₂
    have h1 := (evalDelta_mem_treeInterval hu0 hu1 T₁ δ₁ hδ₁).1
    have h2 := (evalDelta_mem_treeInterval hu0 hu1 T₂ δ₂ hδ₂).2
    linarith

/-- All-tree hardware-invariance biconditional over any finite family `ℱ` of schedules. -/
theorem all_trees_hardware_invariant_iff {u : ℝ} (hu0 : 0 ≤ u) (hu1 : u < 1)
    (ℱ : List (SumTree ℝ)) :
    (∀ T ∈ ℱ, ∀ δ : DeltaTree, ValidDelta u T δ → 0 < evalDelta T δ) ↔
    (∀ T ∈ ℱ, 0 < treeLo u T) := by
  constructor
  · intro hall T hT; exact (all_delta_pos_iff_treeLo_pos hu0 hu1 T).mp (hall T hT)
  · intro hlo T hT δ hδ; exact (all_delta_pos_iff_treeLo_pos hu0 hu1 T).mpr (hlo T hT) δ hδ

/-- Exact interval strictly sharpens the per-leaf depth envelope. -/
theorem perLeaf_envelope_le_treeLo {u : ℝ} (hu : 0 ≤ u) (T : SumTree ℝ) :
    T.exactSum - (weightedAbsSum u T - T.absSum) ≤ treeLo u T := by
  rcases exists_validDelta_eq_treeLo hu T with ⟨δ, hδ, heq⟩
  have hlow := (abs_le.mp (abs_evalDelta_sub_exactSum_le hu T δ hδ)).1
  linarith

def earlyCancelTree : SumTree ℝ :=
  .add (.add (.leaf 100) (.leaf (-100))) (.leaf (1 / 20))

def delayedCancelTree : SumTree ℝ :=
  .add (.add (.leaf 100) (.leaf (1 / 20))) (.leaf (-100))

def rivalLeaf : SumTree ℝ := .leaf (1 / 25)

/-- Tree-structure separation: early cancellation passes `treeLo > rival`, delayed fails,
    and conservative per-leaf envelopes miss even the early-cancellation tree. -/
theorem early_vs_delayed_cancellation_separation :
    treeHi (1 / 1000) rivalLeaf < treeLo (1 / 1000) earlyCancelTree ∧
    treeLo (1 / 1000) delayedCancelTree < treeHi (1 / 1000) rivalLeaf ∧
    earlyCancelTree.exactSum -
      (weightedAbsSum (1 / 1000) earlyCancelTree - earlyCancelTree.absSum) <
      treeHi (1 / 1000) rivalLeaf := by
  norm_num [earlyCancelTree, delayedCancelTree, rivalLeaf, treeLo, treeHi,
    SumTree.exactSum, weightedAbsSum, SumTree.absSum]

/-! ## Section 2: Unconditional Native IEEE-754 `Binary32.project` Hardware-Flip Witnesses -/

/-- Native IEEE-754 `binary32` RNE addition via `VerificationKernel.Kernel.Binary32.project`. -/
def flAdd32 (x y : ℝ) : ℝ := Binary32.project (x + y)

/-- Native IEEE-754 `binary32` RNE multiplication via `VerificationKernel.Kernel.Binary32.project`. -/
def flMul32 (x y : ℝ) : ℝ := Binary32.project (x * y)

/-- Native IEEE-754 `binary32` fused multiply-add (single rounding) via `Binary32.project`. -/
def flFMA32 (a b c : ℝ) : ℝ := Binary32.project (a * b + c)

/-- Evaluate a `SumTree ℝ` using native IEEE-754 `binary32` RNE addition. -/
def evalFl32 : SumTree ℝ → ℝ
  | .leaf a => a
  | .add l r => flAdd32 (evalFl32 l) (evalFl32 r)

private lemma realValue_word_zero : Binary32.realValue (false, ⟨0x00000000, by decide⟩) = 0 := by
  have ht : Binary32.wordTicks (false, ⟨0x00000000, by decide⟩) = 0 := by decide
  rw [Binary32.realValue, ht]; norm_num

private lemma realValue_word_one : Binary32.realValue (false, ⟨0x3f800000, by decide⟩) = 1 := by
  have ht : Binary32.wordTicks (false, ⟨0x3f800000, by decide⟩) = (2 ^ 149 : ℤ) := by decide
  rw [Binary32.realValue, ht]; norm_num

private lemma realValue_word_onePrev :
    Binary32.realValue (false, ⟨0x3f7fffff, by decide⟩) = 1 - (2 : ℝ) ^ (-24 : ℤ) := by
  have ht : Binary32.wordTicks (false, ⟨0x3f7fffff, by decide⟩) = ((2 ^ 24 - 1 : ℕ) * 2 ^ 125 : ℤ) := by
    decide
  rw [Binary32.realValue, ht]; norm_num

private lemma realValue_word_threeQuarters :
    Binary32.realValue (false, ⟨0x3f400000, by decide⟩) = (3 / 4 : ℝ) := by
  have ht : Binary32.wordTicks (false, ⟨0x3f400000, by decide⟩) = (3 * 2 ^ 147 : ℤ) := by decide
  rw [Binary32.realValue, ht]; norm_num

private lemma realValue_word_negQuarter :
    Binary32.realValue (true, ⟨0x3e800000, by decide⟩) = -(1 / 4 : ℝ) := by
  have ht : Binary32.wordTicks (true, ⟨0x3e800000, by decide⟩) = -(2 ^ 147 : ℤ) := by decide
  rw [Binary32.realValue, ht]; norm_num

private lemma realValue_word_2pow24 :
    Binary32.realValue (false, ⟨0x4b800000, by decide⟩) = (2 ^ 24 : ℝ) := by
  have ht : Binary32.wordTicks (false, ⟨0x4b800000, by decide⟩) = (2 ^ 173 : ℤ) := by decide
  rw [Binary32.realValue, ht]; norm_num

private lemma realValue_word_2pow24_next :
    Binary32.realValue (false, ⟨0x4b800001, by decide⟩) = (2 ^ 24 : ℝ) + 2 := by
  have ht : Binary32.wordTicks (false, ⟨0x4b800001, by decide⟩) = ((2 ^ 23 + 1 : ℕ) * 2 ^ 150 : ℤ) := by
    decide
  rw [Binary32.realValue, ht]; norm_num

private lemma realValue_word_neg2powNeg46 :
    Binary32.realValue (true, ⟨0x28800000, by decide⟩) = -((2 : ℝ) ^ (-46 : ℤ)) := by
  have ht : Binary32.wordTicks (true, ⟨0x28800000, by decide⟩) = -(2 ^ 103 : ℤ) := by decide
  rw [Binary32.realValue, ht]; norm_num

private lemma project_2pow24_add_half :
    Binary32.project ((2 ^ 24 : ℝ) + (1 / 2 : ℝ)) = (2 ^ 24 : ℝ) := by
  have hcell := Binary32.project_positive_cell 0x4b800000 (by decide) ((2 ^ 24 : ℝ) + 1 / 2)
  dsimp only at hcell
  rw [realValue_word_2pow24, realValue_word_2pow24_next] at hcell
  rw [hcell (by norm_num) (by norm_num)]
  norm_num

private lemma project_unfused_mul_eq_one :
    Binary32.project ((1 + (2 : ℝ) ^ (-23 : ℤ)) * (1 - (2 : ℝ) ^ (-23 : ℤ))) = 1 := by
  have hcell := Binary32.project_positive_cell 0x3f7fffff (by decide)
    ((1 + (2 : ℝ) ^ (-23 : ℤ)) * (1 - (2 : ℝ) ^ (-23 : ℤ)))
  dsimp only at hcell
  rw [realValue_word_onePrev, realValue_word_one] at hcell
  rw [hcell (by norm_num) (by norm_num)]
  norm_num

def flipTreeLTR : SumTree ℝ :=
  .add (.add (.add (.add (.leaf (2 ^ 24)) (.leaf (1 / 2))) (.leaf (1 / 2)))
    (.leaf (-(2 ^ 24)))) (.leaf (-(1 / 4)))

def flipTreeGrouped : SumTree ℝ :=
  .add (.add (.leaf (2 ^ 24)) (.leaf (-(2 ^ 24))))
    (.add (.add (.leaf (1 / 2)) (.leaf (1 / 2))) (.leaf (-(1 / 4))))

/-- **Unconditional Native IEEE-754 `Binary32` Parenthesization Sign-Flip Witness:**
    Both trees sum the exact same 5 terms to `+3/4 > 0`, yet under `Binary32.project` RNE addition
    `flipTreeGrouped` evaluates to `+3/4 > 0` while `flipTreeLTR` flips to `-1/4 < 0`. -/
theorem binary32_parenthesization_sign_flip :
    flipTreeLTR.exactSum = 3 / 4 ∧
    flipTreeGrouped.exactSum = 3 / 4 ∧
    evalFl32 flipTreeGrouped = 3 / 4 ∧
    evalFl32 flipTreeLTR = -(1 / 4) ∧
    evalFl32 flipTreeLTR < 0 ∧
    0 < evalFl32 flipTreeGrouped := by
  have hp0 : Binary32.project 0 = 0 := by
    have h := Binary32.project_fixes_word (false, ⟨0x00000000, by decide⟩)
    rwa [realValue_word_zero] at h
  have hp1 : Binary32.project 1 = 1 := by
    have h := Binary32.project_fixes_word (false, ⟨0x3f800000, by decide⟩)
    rwa [realValue_word_one] at h
  have hp34 : Binary32.project (3 / 4 : ℝ) = 3 / 4 := by
    have h := Binary32.project_fixes_word (false, ⟨0x3f400000, by decide⟩)
    rwa [realValue_word_threeQuarters] at h
  have hpm14 : Binary32.project (-(1 / 4 : ℝ)) = -(1 / 4) := by
    have h := Binary32.project_fixes_word (true, ⟨0x3e800000, by decide⟩)
    rwa [realValue_word_negQuarter] at h
  have hgrp : evalFl32 flipTreeGrouped = 3 / 4 := by
    simp only [flipTreeGrouped, evalFl32, flAdd32]
    have h1 : (2 ^ 24 : ℝ) + -(2 ^ 24 : ℝ) = 0 := by ring
    have h2 : (1 / 2 : ℝ) + 1 / 2 = 1 := by norm_num
    have h3 : (1 : ℝ) + -(1 / 4 : ℝ) = 3 / 4 := by norm_num
    have h4 : (0 : ℝ) + 3 / 4 = 3 / 4 := by norm_num
    rw [h1, hp0, h2, hp1, h3, hp34, h4, hp34]
  have hltr : evalFl32 flipTreeLTR = -(1 / 4) := by
    simp only [flipTreeLTR, evalFl32, flAdd32]
    have h1 : (2 ^ 24 : ℝ) + -(2 ^ 24 : ℝ) = 0 := by ring
    have h2 : (0 : ℝ) + -(1 / 4 : ℝ) = -(1 / 4) := by norm_num
    rw [project_2pow24_add_half, project_2pow24_add_half, h1, hp0, h2, hpm14]
  refine ⟨by norm_num [flipTreeLTR, SumTree.exactSum],
    by norm_num [flipTreeGrouped, SumTree.exactSum], hgrp, hltr, by linarith, by linarith⟩

/-- **Unconditional Native IEEE-754 `Binary32` FMA-Toggle Argmax Flip Witness:**
    Comparing `L1 = (1 + 2⁻²³)(1 - 2⁻²³) - 1` against `L2 = -2⁻⁴⁷`: exact arithmetic and fused
    `flFMA32` both rank `L1 < L2`, whereas unfused `flAdd32 (flMul32 a b) c = 0 > L2` flips the
    winner to `L1`. -/
theorem binary32_fma_toggle_argmax_flip :
    let a : ℝ := 1 + (2 : ℝ) ^ (-23 : ℤ)
    let b : ℝ := 1 - (2 : ℝ) ^ (-23 : ℤ)
    let c : ℝ := -1
    let L2 : ℝ := -((2 : ℝ) ^ (-47 : ℤ))
    (a * b + c < L2) ∧
    (flFMA32 a b c < L2) ∧
    (L2 < flAdd32 (flMul32 a b) c) := by
  intro a b c L2
  have hp0 : Binary32.project 0 = 0 := by
    have h := Binary32.project_fixes_word (false, ⟨0x00000000, by decide⟩)
    rwa [realValue_word_zero] at h
  have hpm46 : Binary32.project (-((2 : ℝ) ^ (-46 : ℤ))) = -((2 : ℝ) ^ (-46 : ℤ)) := by
    have h := Binary32.project_fixes_word (true, ⟨0x28800000, by decide⟩)
    rwa [realValue_word_neg2powNeg46] at h
  have hexact : a * b + c = -((2 : ℝ) ^ (-46 : ℤ)) := by
    dsimp only [a, b, c]; norm_num
  have hfma : flFMA32 a b c = -((2 : ℝ) ^ (-46 : ℤ)) := by
    unfold flFMA32
    rw [hexact, hpm46]
  have hunf : flAdd32 (flMul32 a b) c = 0 := by
    unfold flAdd32 flMul32
    rw [show a * b = (1 + (2 : ℝ) ^ (-23 : ℤ)) * (1 - (2 : ℝ) ^ (-23 : ℤ)) from rfl,
      project_unfused_mul_eq_one]
    dsimp only [c]
    norm_num [hp0]
  have hpow : (2 : ℝ) ^ (-46 : ℤ) = 2 * (2 : ℝ) ^ (-47 : ℤ) := by norm_num
  have hpos : (0 : ℝ) < (2 : ℝ) ^ (-47 : ℤ) := by positivity
  refine ⟨?_, ?_, ?_⟩
  · rw [hexact]; dsimp only [L2]; linarith
  · rw [hfma]; dsimp only [L2]; linarith
  · rw [hunf]; dsimp only [L2]; linarith

end

end ExactNumerics.IEEE754.ReductionTreeHardwareInvariance
