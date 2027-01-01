import Mathlib
import ExactNumerics.IEEE754.ReductionTreeHardwareInvariance

/-!
# Native (`Binary32` & Reduction-Tree) Chart-Cell Fracture Witnesses (`BN2`)

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only,
pure `NO DATA` / `law` extent) unconditional native IEEE-754 `Binary32` chart-cell fracture
witnesses via `ExactNumerics.IEEE754.ReductionTreeHardwareInvariance`:
- `decisionCell` (lifted pure preimage definition `{x | D x = y}`),
- `decidePositive`,
- `native_binary32_parenthesization_nerve_fracture` (`BN2a`),
- `native_binary32_fma_toggle_nerve_fracture` (`BN2b`).

Note (`EN-SNIP-4`): The 5 RDT Čech-nerve and Eckmann–Hodge Betti bridge theorems (`BN1a..d`)
live downstream in `exact-numerics/Bridges/AtlasWhitebox/IdealVsNativeChartNerveBettiBridge.lean`.
-/

set_option autoImplicit false

namespace ExactNumerics.ChartStability.IdealVsNativeBinary32

open ExactNumerics.IEEE754.ReductionTreeHardwareInvariance

noncomputable section

/-- Decision cell (preimage) of class `y` under decision function `D : E → Y`. -/
def decisionCell {E : Type*} {Y : Type*} (D : E → Y) (y : Y) : Set E :=
  {x : E | D x = y}

/-! ## Section 2: Unconditional Native `Binary32` Nerve-Fracture Converse (`BN2`) -/

/-- Binary sign decision rule `decideSign score x := (0 < score x)`. -/
def decidePositive (s : ℝ) : Bool := decide (0 < s)

/-- **Unconditional Native `Binary32` Parenthesization Chart-Cell Fracture Witness (`BN2a`):**
    Evaluating the exact same 5-term ideal sum (`+3/4 > 0`) on a nonempty chart ball `U = {0}`:
    - Ideal `ℝ` and grouped `Binary32` (`flipTreeGrouped`) both preserve `U ∩ decisionCell = U`
      (nonempty chart vertex survives in the Čech nerve);
    - Left-to-right `Binary32` (`flipTreeLTR`) evaluates to `-1/4 < 0`, flipping the winner so
      `U ∩ decisionCell = ∅ ≠ U`, fracturing the native chart nerve away from the ideal nerve! -/
theorem native_binary32_parenthesization_nerve_fracture :
    let U : Set ℝ := Metric.closedBall 0 0
    let D_ideal : ℝ → Bool := fun _ => decidePositive flipTreeLTR.exactSum
    let D_grp : ℝ → Bool := fun _ => decidePositive (evalFl32 flipTreeGrouped)
    let D_ltr : ℝ → Bool := fun _ => decidePositive (evalFl32 flipTreeLTR)
    (U ∩ decisionCell D_ideal true = U) ∧
    (U ∩ decisionCell D_grp true = U) ∧
    (U ∩ decisionCell D_ltr true = ∅) ∧
    (U ∩ decisionCell D_ltr true ≠ U ∩ decisionCell D_ideal true) := by
  intro U D_ideal D_grp D_ltr
  rcases binary32_parenthesization_sign_flip with ⟨hexL, _, hgrp, hltr, hneg, hpos⟩
  have hdi : D_ideal 0 = true := by
    simp [D_ideal, decidePositive, hexL]
  have hdg : D_grp 0 = true := by
    simp [D_grp, decidePositive, hpos]
  have hdl : D_ltr 0 = false := by
    simp only [D_ltr, decidePositive, decide_eq_false_iff_not, not_lt]
    linarith
  have hU_eq : U = {0} := Metric.closedBall_zero
  have h1 : U ∩ decisionCell D_ideal true = U := by
    ext x; rw [hU_eq]; simp [decisionCell, D_ideal, decidePositive, hexL]
  have h2 : U ∩ decisionCell D_grp true = U := by
    ext x; rw [hU_eq]; simp [decisionCell, D_grp, decidePositive, hpos]
  have h3 : U ∩ decisionCell D_ltr true = ∅ := by
    ext x
    rw [hU_eq]
    simp only [Set.mem_inter_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, iff_false, not_and]
    intro hx
    subst hx
    change ¬ (D_ltr 0 = true)
    rw [hdl]
    exact Bool.false_ne_true
  have hne : U ∩ decisionCell D_ltr true ≠ U ∩ decisionCell D_ideal true := by
    rw [h3, h1, hU_eq]
    exact (Set.singleton_ne_empty 0).symm
  exact ⟨h1, h2, h3, hne⟩

/-- **Unconditional Native `Binary32` FMA-Toggle Chart-Cell Fracture Witness (`BN2b`):**
    Comparing `a * b + c` against rival `L2 = -2⁻⁴⁷` on `U = {0}`: ideal `ℝ` and fused `flFMA32`
    both preserve rival `L2` as winner (`U ∩ cell = U`), while unfused `flAdd32 (flMul32 a b) c`
    flips the winner and empties the cell (`U ∩ cell = ∅`). -/
theorem native_binary32_fma_toggle_nerve_fracture :
    let a : ℝ := 1 + (2 : ℝ) ^ (-23 : ℤ)
    let b : ℝ := 1 - (2 : ℝ) ^ (-23 : ℤ)
    let c : ℝ := -1
    let L2 : ℝ := -((2 : ℝ) ^ (-47 : ℤ))
    let U : Set ℝ := Metric.closedBall 0 0
    let D_ideal : ℝ → Bool := fun _ => decide (a * b + c < L2)
    let D_fma : ℝ → Bool := fun _ => decide (flFMA32 a b c < L2)
    let D_unfused : ℝ → Bool := fun _ => decide (flAdd32 (flMul32 a b) c < L2)
    (U ∩ decisionCell D_ideal true = U) ∧
    (U ∩ decisionCell D_fma true = U) ∧
    (U ∩ decisionCell D_unfused true = ∅) := by
  intro a b c L2 U D_ideal D_fma D_unfused
  rcases binary32_fma_toggle_argmax_flip with ⟨hid, hfm, hunf⟩
  have hU_eq : U = {0} := Metric.closedBall_zero
  refine ⟨?_, ?_, ?_⟩
  · ext x; rw [hU_eq]; simp only [Set.mem_inter_iff, Set.mem_singleton_iff, and_iff_left_iff_imp]
    intro _; exact decide_eq_true hid
  · ext x; rw [hU_eq]; simp only [Set.mem_inter_iff, Set.mem_singleton_iff, and_iff_left_iff_imp]
    intro _; exact decide_eq_true hfm
  · ext x
    rw [hU_eq]
    simp only [Set.mem_inter_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, iff_false, not_and]
    intro hx
    subst hx
    change ¬ (decide (flAdd32 (flMul32 a b) c < L2) = true)
    rw [decide_eq_true_iff]
    linarith

end

end ExactNumerics.ChartStability.IdealVsNativeBinary32
