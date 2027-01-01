import Mathlib
import ExactNumerics.IEEE754.FixedFanFlipCore
import VerificationKernel.Kernel.Numerics.RoundedTreeError

/-!
# Coupled Floating-Point & Adversarial Cancellation-Flip Law (`FloatCancellationFlipLaw`)

Machine-checked, `0 sorry` formalization combining `ExactNumerics.IEEE754.FixedFanFlipCore`
(`κ = 2 * CS - 1`, `r* = 1 / κ`) with Higham's order-independent IEEE-754 summation rounding
calculus (Higham, *Accuracy and Stability of Numerical Algorithms*, Ch. 3–4) and Murray's
floating-point-sound perturbation certification (`2603.13334`):

1. **First-Principles Higham `γ_n` & Order-Independent Summation Tree Bound:**
   - `higham_lemma_3_1`: `(1 + u)^n - 1 ≤ γ_n := n u / (1 - n u)` for `0 ≤ u`, `n u < 1`.
   - `SumTree` & `RoundedEval`: arbitrary binary summation trees (covering every sequential,
     pairwise, and parallel GPU reduction order) with per-addition rounding `|fl(a+b)-(a+b)| ≤ u |a+b|`.
   - `roundedEval_higham_bound`: `|v - t.exactSum| ≤ γ_{t.depth} * t.absSum` across ALL orders.
2. **Rounding-Only Sharp Fixed-Fan Law:**
   - `rounding_only_safe_margin`: `γ * (2 * CS - 1) < 1 → 0 < flSum` (across all summation orders).
   - `rounding_only_boundary_zero_attained`, `rounding_only_flip_of_gt`, `rounding_only_sharp_iff`:
     exact `↔` characterization showing `γ * (2 * CS - 1) < 1` (`γ < r*`) is necessary and sufficient.
3. **Coupled Adversarial + IEEE-754 Sharp Laws (`Murray 2603.13334` + Exact Hyperbolic Upgrade):**
   - `coupled_murray_safe_margin`: under simultaneous relative perturbation `|δ_i| ≤ ε |f_i|` and
     Higham summation rounding `|flSum - ∑ (f_i + δ_i)| ≤ γ ∑ |f_i + δ_i|`,
     `(ε + γ * (1 + ε)) * (2 * CS - 1) < 1 → 0 < flSum`.
   - `coupled_box_sharp_iff`, `coupled_box_boundary_zero_attained`, `coupled_box_flips_above`:
     exact `↔` sharpness and zero-attainment under the box-envelope rounding class `γ (1 + ε) G`.
   - **Strictly Sharper Realized-Mass Hyperbolic Law (`coupled_realized_sharp_iff`):**
     for `0 ≤ ε ≤ 1`, `0 ≤ γ ≤ 1`, under the *realized* perturbed gross-mass rounding bound
     `γ * ∑ |f_i + δ_i|`, the exact necessary-and-sufficient no-flip condition is the hyperbolic
     velocity-addition law `((ε + γ) / (1 + ε * γ)) * (2 * CS - 1) < 1`, attained at exact `0`
     and strictly flipping above, with exact positive slack `2 * ε * γ * posMass s f` over the
     conservative box bound (`coupled_realized_slack_gap`).
4. **Silent `bf16` Cancellation-Injection Flip & Format Separation Theorem:**
   - `cancellation_injection_silent_rounding_flip`: wired to `ControlFlipLaw.cancellation_injection_exact`,
     proving balanced `(+c, -c)` injection preserves exact real margin `M > 0` while breaching
     `γ * (2 * CS' - 1) > 1` and exhibiting a negative value admitted by the rounding-error envelope.
   - `format_separation_by_cancellation_injection` & `bf16_vs_fp32_silent_flip`: for any two
     precision formats `0 ≤ γ_fine < γ_coarse` (instantiated to `fp32` `u = 2⁻²⁴` vs `bf16` `u = 2⁻⁸`),
     an explicit balanced injection leaves the exact margin unchanged. Every value in the fine-format
     error envelope is positive, while the coarse-format envelope contains a negative value.
     `ExactNumerics.IEEE754.BitExactSummation` treats evaluation of actual integer-tick trees.

Extent: pure `NO DATA` / `law` (arbitrary finite contributor sets `s : Finset ι`, arbitrary real
fans `f : ι → ℝ`, arbitrary binary summation trees `SumTree ℝ`, symbolic rounding parameters;
zero stored weights or empirical fixtures).
-/

namespace ExactNumerics.IEEE754.FloatCancellationFlipLaw

open scoped BigOperators
open Finset
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open VerificationKernel.Foundations.Numerics.FloatCancellationFlipLaw
open ExactNumerics.IEEE754.FixedFanFlipCore

/-! ## 1. Higham `γ_n` Constant & Order-Independent Binary Summation Tree Bound -/

section HighamTree

theorem highamGamma_nonneg {n : ℕ} {u : ℝ} (hu : 0 ≤ u) (hnu : (n : ℝ) * u < 1) :
    0 ≤ highamGamma n u :=
  div_nonneg (mul_nonneg (Nat.cast_nonneg n) hu) (sub_pos.mpr hnu).le

theorem highamGamma_pos {n : ℕ} {u : ℝ} (hn : 0 < n) (hu : 0 < u) (hnu : (n : ℝ) * u < 1) :
    0 < highamGamma n u :=
  div_pos (mul_pos (Nat.cast_pos.mpr hn) hu) (sub_pos.mpr hnu)

/-- Coarser unit roundoff `u₁ < u₂` yields strictly larger Higham factor `γ_n(u₁) < γ_n(u₂)`. -/
theorem highamGamma_strictMono_u {n : ℕ} {u₁ u₂ : ℝ}
    (hn : 0 < n) (hu12 : u₁ < u₂) (hnu2 : (n : ℝ) * u₂ < 1) :
    highamGamma n u₁ < highamGamma n u₂ := by
  have hn_pos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have h12 : (n : ℝ) * u₁ < (n : ℝ) * u₂ := mul_lt_mul_of_pos_left hu12 hn_pos
  have hd1 : 0 < 1 - (n : ℝ) * u₁ := by linarith
  have hd2 : 0 < 1 - (n : ℝ) * u₂ := by linarith
  unfold highamGamma
  rw [div_lt_div_iff₀ hd1 hd2]
  nlinarith

end HighamTree

/-! ## 2. Rounding-Only Sharp Fixed-Fan Law -/

section RoundingOnly

variable {ι : Type*}

/-- Exact boundary zero attainment for rounding-only errors at `γ = r* = 1 / (2 * CS - 1)`. -/
theorem rounding_only_boundary_zero_attained {s : Finset ι} {f : ι → ℝ}
    (hM : 0 < fanMargin s f) :
    HighamSumBound s f (flipRadius s f) 0 := by
  unfold HighamSumBound
  have hG : 0 < grossMass s f := grossMass_pos_of_margin_pos hM
  rw [zero_sub, abs_neg, abs_of_pos hM, flipRadius_eq_margin_div_grossMass,
    div_mul_cancel₀ _ hG.ne']

/-- Strict rounding-only flip whenever `γ * (2 * CS - 1) > 1`. -/
theorem rounding_only_flip_of_gt {s : Finset ι} {f : ι → ℝ} {γ : ℝ}
    (hM : 0 < fanMargin s f) (hgt : 1 < γ * (2 * classShare s f - 1)) :
    ∃ flSum : ℝ, HighamSumBound s f γ flSum ∧ flSum < 0 := by
  have hG : 0 < grossMass s f := grossMass_pos_of_margin_pos hM
  have hγG : fanMargin s f < γ * grossMass s f := by
    rw [← kappa_eq_two_classShare_sub_one hM.ne'] at hgt
    unfold kappa at hgt
    have hmul : γ * (grossMass s f / fanMargin s f) = γ * grossMass s f / fanMargin s f := by
      ring
    rw [hmul, one_lt_div hM] at hgt
    exact hgt
  refine ⟨fanMargin s f - γ * grossMass s f, ?_, by linarith⟩
  unfold HighamSumBound
  have hγ : 0 ≤ γ := by nlinarith
  have hsub : fanMargin s f - γ * grossMass s f - fanMargin s f = -(γ * grossMass s f) := by ring
  rw [hsub, abs_neg, abs_of_nonneg (mul_nonneg hγ hG.le)]

/-- **Rounding-Only Sharp Characterization (`↔`):**
every Higham-bounded rounded sum stays positive iff `γ * (2 * CS - 1) < 1`. -/
theorem rounding_only_sharp_iff {s : Finset ι} {f : ι → ℝ} (hM : 0 < fanMargin s f)
    {γ : ℝ} (hγ : 0 ≤ γ) :
    (∀ flSum : ℝ, HighamSumBound s f γ flSum → 0 < flSum) ↔
      γ * (2 * classShare s f - 1) < 1 := by
  constructor
  · intro hall
    have hG : 0 < grossMass s f := grossMass_pos_of_margin_pos hM
    have hfl : HighamSumBound s f γ (fanMargin s f - γ * grossMass s f) := by
      unfold HighamSumBound
      have hsub : fanMargin s f - γ * grossMass s f - fanMargin s f = -(γ * grossMass s f) := by ring
      rw [hsub, abs_neg, abs_of_nonneg (mul_nonneg hγ hG.le)]
    have hpos := hall _ hfl
    rw [← kappa_eq_two_classShare_sub_one hM.ne']
    unfold kappa
    have hmul : γ * (grossMass s f / fanMargin s f) = γ * grossMass s f / fanMargin s f := by ring
    rw [hmul, div_lt_one hM]
    linarith
  · intro hcond flSum hfl
    exact rounding_only_safe_margin hM hcond hfl

end RoundingOnly

/-! ## 3. Coupled Adversarial Perturbation + IEEE-754 Rounding Laws -/

section CoupledPerturbationAndRounding

variable {ι : Type*}

/-- Conservative box-envelope Higham rounding bound over the perturbation box `|δ_i| ≤ ε |f_i|`:
`|flSum - ∑ (f_i + δ_i)| ≤ γ * (1 + ε) * G`. -/
def HighamBoxBound (s : Finset ι) (f : ι → ℝ) (ε γ : ℝ) (δ : ι → ℝ) (flSum : ℝ) : Prop :=
  |flSum - fanMargin s (fun i => f i + δ i)| ≤ γ * (1 + ε) * grossMass s f

/-- Triangle-inequality bound on the perturbed gross mass: `G(f + δ) ≤ (1 + ε) * G(f)`. -/
theorem grossMass_perturbed_le {s : Finset ι} {f δ : ι → ℝ} {ε : ℝ}
    (hadm : AdmissibleRel s f ε δ) :
    grossMass s (fun i => f i + δ i) ≤ (1 + ε) * grossMass s f := by
  unfold grossMass
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i hi => ?_
  have htri : |f i + δ i| ≤ |f i| + |δ i| := abs_add_le (f i) (δ i)
  have hle : |δ i| ≤ ε * |f i| := hadm i hi
  linarith

/-- Every realized-mass Higham rounding bound lies inside the conservative box-envelope bound. -/
theorem highamSumBound_implies_boxBound {s : Finset ι} {f δ : ι → ℝ} {ε γ flSum : ℝ}
    (hγ : 0 ≤ γ) (hadm : AdmissibleRel s f ε δ)
    (hfl : HighamSumBound s (fun i => f i + δ i) γ flSum) :
    HighamBoxBound s f ε γ δ flSum := by
  unfold HighamBoxBound HighamSumBound at *
  calc |flSum - fanMargin s (fun i => f i + δ i)|
      ≤ γ * grossMass s (fun i => f i + δ i) := hfl
    _ ≤ γ * ((1 + ε) * grossMass s f) :=
        mul_le_mul_of_nonneg_left (grossMass_perturbed_le hadm) hγ
    _ = γ * (1 + ε) * grossMass s f := by ring

/-- Coupled box-envelope lower bound: `M * (1 - (ε + γ * (1 + ε)) * (2 * CS - 1)) ≤ flSum`. -/
theorem coupled_box_lower_bound {s : Finset ι} {f δ : ι → ℝ} {ε γ flSum : ℝ}
    (hM : fanMargin s f ≠ 0) (hadm : AdmissibleRel s f ε δ)
    (hfl : HighamBoxBound s f ε γ δ flSum) :
    fanMargin s f * (1 - (ε + γ * (1 + ε)) * (2 * classShare s f - 1)) ≤ flSum := by
  unfold HighamBoxBound at hfl
  rw [← kappa_eq_two_classShare_sub_one hM]
  have h1 : fanMargin s f - ε * grossMass s f ≤ fanMargin s (fun i => f i + δ i) :=
    perturbed_margin_lower_bound hadm
  have h2 : fanMargin s (fun i => f i + δ i) - γ * (1 + ε) * grossMass s f ≤ flSum := by
    linarith [neg_abs_le (flSum - fanMargin s (fun i => f i + δ i))]
  have heq : fanMargin s f * (1 - (ε + γ * (1 + ε)) * kappa s f) =
      fanMargin s f - (ε + γ * (1 + ε)) * grossMass s f := by
    unfold kappa
    field_simp [hM]
  linarith

/-- **Coupled Adversarial + IEEE-754 Safe Margin (`Murray 2603.13334`):**
under simultaneous coordinatewise relative perturbation `|δ_i| ≤ ε |f_i|` and Higham rounding
`|flSum - ∑ (f_i + δ_i)| ≤ γ ∑ |f_i + δ_i|`, if `(ε + γ * (1 + ε)) * (2 * CS - 1) < 1`
then `0 < flSum` across ALL summation orders. -/
theorem coupled_murray_safe_margin {s : Finset ι} {f δ : ι → ℝ} {ε γ flSum : ℝ}
    (hM : 0 < fanMargin s f) (hγ : 0 ≤ γ) (hadm : AdmissibleRel s f ε δ)
    (hfl : HighamSumBound s (fun i => f i + δ i) γ flSum)
    (hcond : (ε + γ * (1 + ε)) * (2 * classShare s f - 1) < 1) :
    0 < flSum := by
  have hbox := highamSumBound_implies_boxBound hγ hadm hfl
  have hlow := coupled_box_lower_bound hM.ne' hadm hbox
  have hpos : 0 < fanMargin s f * (1 - (ε + γ * (1 + ε)) * (2 * classShare s f - 1)) :=
    mul_pos hM (sub_pos.mpr hcond)
  linarith

/-- Exact boundary zero attainment for the coupled box-envelope class at
`(ε + γ * (1 + ε)) * (2 * CS - 1) = 1`. -/
theorem coupled_box_boundary_zero_attained {s : Finset ι} {f : ι → ℝ} {ε γ : ℝ}
    (hM : 0 < fanMargin s f) (hε : 0 ≤ ε) (hγ : 0 ≤ γ)
    (heq : (ε + γ * (1 + ε)) * (2 * classShare s f - 1) = 1) :
    AdmissibleRel s f ε (adversarialPert f ε) ∧
      HighamBoxBound s f ε γ (adversarialPert f ε) 0 := by
  refine ⟨adversarialPert_admissible s f hε, ?_⟩
  unfold HighamBoxBound
  rw [adversarialPert_margin_eq, zero_sub, abs_neg]
  have hG : 0 < grossMass s f := grossMass_pos_of_margin_pos hM
  have hsum : (ε + γ * (1 + ε)) * grossMass s f = fanMargin s f := by
    rw [← kappa_eq_two_classShare_sub_one hM.ne'] at heq
    unfold kappa at heq
    have h1 : (ε + γ * (1 + ε)) * grossMass s f / fanMargin s f = 1 := by
      simpa [mul_div_assoc] using heq
    exact (div_eq_one_iff_eq hM.ne').mp h1
  have hval : fanMargin s f - ε * grossMass s f = γ * (1 + ε) * grossMass s f := by linarith
  rw [hval, abs_of_nonneg (by positivity)]

/-- Strict flip above the coupled box-envelope threshold `(ε + γ * (1 + ε)) * (2 * CS - 1) > 1`. -/
theorem coupled_box_flips_above {s : Finset ι} {f : ι → ℝ} {ε γ : ℝ}
    (hM : 0 < fanMargin s f) (hε : 0 ≤ ε) (hγ : 0 ≤ γ)
    (hgt : 1 < (ε + γ * (1 + ε)) * (2 * classShare s f - 1)) :
    ∃ flSum : ℝ, AdmissibleRel s f ε (adversarialPert f ε) ∧
      HighamBoxBound s f ε γ (adversarialPert f ε) flSum ∧ flSum < 0 := by
  have hG : 0 < grossMass s f := grossMass_pos_of_margin_pos hM
  let flSum := fanMargin s f - (ε + γ * (1 + ε)) * grossMass s f
  refine ⟨flSum, adversarialPert_admissible s f hε, ?_, ?_⟩
  · unfold HighamBoxBound
    rw [adversarialPert_margin_eq]
    have hsub : flSum - (fanMargin s f - ε * grossMass s f) = -(γ * (1 + ε) * grossMass s f) := by
      dsimp [flSum]; ring
    rw [hsub, abs_neg, abs_of_nonneg (by positivity)]
  · rw [← kappa_eq_two_classShare_sub_one hM.ne'] at hgt
    unfold kappa at hgt
    have h1 : 1 < (ε + γ * (1 + ε)) * grossMass s f / fanMargin s f := by
      simpa [mul_div_assoc] using hgt
    have h2 := (one_lt_div hM).mp h1
    dsimp [flSum]
    linarith

/-- **Sharp Coupled Box-Envelope Characterization (`↔`):**
every perturbation `|δ_i| ≤ ε |f_i|` and box-rounded sum `|err| ≤ γ (1 + ε) G` stays positive
iff `(ε + γ * (1 + ε)) * (2 * CS - 1) < 1`. -/
theorem coupled_box_sharp_iff {s : Finset ι} {f : ι → ℝ} {ε γ : ℝ}
    (hM : 0 < fanMargin s f) (hε : 0 ≤ ε) (hγ : 0 ≤ γ) :
    (∀ (δ : ι → ℝ) (flSum : ℝ),
        AdmissibleRel s f ε δ → HighamBoxBound s f ε γ δ flSum → 0 < flSum) ↔
      (ε + γ * (1 + ε)) * (2 * classShare s f - 1) < 1 := by
  constructor
  · intro hall
    by_contra hnot
    push Not at hnot
    rcases eq_or_lt_of_le hnot with heq | hgt
    · obtain ⟨hadm, hbox⟩ := coupled_box_boundary_zero_attained hM hε hγ heq.symm
      exact lt_irrefl 0 (hall _ 0 hadm hbox)
    · obtain ⟨flSum, hadm, hbox, hneg⟩ := coupled_box_flips_above hM hε hγ hgt
      exact not_lt_of_gt (hall _ flSum hadm hbox) hneg
  · intro hcond δ flSum hadm hbox
    have hlow := coupled_box_lower_bound hM.ne' hadm hbox
    have hpos : 0 < fanMargin s f * (1 - (ε + γ * (1 + ε)) * (2 * classShare s f - 1)) :=
      mul_pos hM (sub_pos.mpr hcond)
    linarith

/-! ### Strictly Sharper Realized-Mass Hyperbolic Law (`(ε + γ) / (1 + ε γ) < 1 / κ`) -/

private theorem sub_mul_abs_mono {γ y₁ y₂ : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1) (hy : y₁ ≤ y₂) :
    y₁ - γ * |y₁| ≤ y₂ - γ * |y₂| := by
  have h1 : |y₂| - |y₁| ≤ |y₂ - y₁| := abs_sub_abs_le_abs_sub y₂ y₁
  have h2 : |y₂ - y₁| = y₂ - y₁ := abs_of_nonneg (sub_nonneg.mpr hy)
  have h3 : γ * (|y₂| - |y₁|) ≤ 1 * (y₂ - y₁) := by
    rcases le_total 0 (|y₂| - |y₁|) with hnn | hnp
    · exact mul_le_mul hγ1 (by linarith) hnn zero_le_one
    · have hle0 : γ * (|y₂| - |y₁|) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hγ0 hnp
      linarith
  linarith

/-- Exact pointwise identity for the realized worst-case perturbation `x ↦ x - ε |x|`
(`0 ≤ ε ≤ 1`): `(x - ε |x|) - γ |x - ε |x|| = (1 + ε γ) x - (ε + γ) |x|`. -/
theorem realized_adversary_pointwise_eq {ε γ : ℝ} (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1) (x : ℝ) :
    (x - ε * |x|) - γ * abs (x - ε * |x|) = (1 + ε * γ) * x - (ε + γ) * |x| := by
  rcases le_total 0 x with hx | hx
  · rw [abs_of_nonneg hx]
    have hnn : 0 ≤ x - ε * x := by nlinarith
    rw [abs_of_nonneg hnn]
    ring
  · rw [abs_of_nonpos hx]
    have hnp : x - ε * (-x) ≤ 0 := by nlinarith
    rw [abs_of_nonpos hnp]
    ring

/-- **Exact Realized-Mass Coupled Lower Bound (`0 ≤ ε ≤ 1`, `0 ≤ γ ≤ 1`):**
under `|δ_i| ≤ ε |f_i|` and realized Higham rounding `|flSum - ∑ (f_i + δ_i)| ≤ γ ∑ |f_i + δ_i|`,
`(1 + ε * γ) * M - (ε + γ) * G ≤ flSum`. -/
theorem coupled_realized_lower_bound {s : Finset ι} {f δ : ι → ℝ} {ε γ flSum : ℝ}
    (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1) (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1)
    (hadm : AdmissibleRel s f ε δ)
    (hfl : HighamSumBound s (fun i => f i + δ i) γ flSum) :
    (1 + ε * γ) * fanMargin s f - (ε + γ) * grossMass s f ≤ flSum := by
  unfold HighamSumBound at hfl
  have h1 : fanMargin s (fun i => f i + δ i) - γ * grossMass s (fun i => f i + δ i) ≤ flSum := by
    linarith [neg_abs_le (flSum - fanMargin s (fun i => f i + δ i))]
  have h2 : (1 + ε * γ) * fanMargin s f - (ε + γ) * grossMass s f ≤
      fanMargin s (fun i => f i + δ i) - γ * grossMass s (fun i => f i + δ i) := by
    unfold fanMargin grossMass
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib,
      ← Finset.sum_sub_distrib]
    refine Finset.sum_le_sum fun i hi => ?_
    rw [← realized_adversary_pointwise_eq hε0 hε1 (f i)]
    exact sub_mul_abs_mono hγ0 hγ1 (by linarith [neg_le_of_abs_le (hadm i hi)])
  linarith

/-- **Exact Quantitative Slack Identity:** the realized-mass sharp lower floor exceeds the
conservative box-envelope floor by `2 * ε * γ * posMass s f` (strictly positive whenever
`ε > 0`, `γ > 0`, and `M > 0`), because adversarial shrinkage of positive fan terms simultaneously
reduces the realized `ℓ₁` rounding budget. -/
theorem coupled_realized_slack_gap (s : Finset ι) (f : ι → ℝ) (ε γ : ℝ) :
    ((1 + ε * γ) * fanMargin s f - (ε + γ) * grossMass s f) -
      (fanMargin s f - (ε + γ * (1 + ε)) * grossMass s f) =
    2 * ε * γ * posMass s f := by
  rw [grossMass_eq_two_posMass_sub_margin]
  ring

/-- Exact evaluation of the worst-case realized rounded sum at `δ_i = -ε |f_i|`. -/
theorem realized_adversary_sum_eq {s : Finset ι} {f : ι → ℝ} {ε γ : ℝ}
    (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1) :
    fanMargin s (fun i => f i + adversarialPert f ε i) -
        γ * grossMass s (fun i => f i + adversarialPert f ε i) =
      (1 + ε * γ) * fanMargin s f - (ε + γ) * grossMass s f := by
  unfold fanMargin grossMass adversarialPert
  rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib,
    ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  dsimp only
  have hrew : f i + -(ε * |f i|) = f i - ε * |f i| := by ring
  rw [hrew, realized_adversary_pointwise_eq hε0 hε1 (f i)]

/-- **Exact Realized-Mass Hyperbolic Sharp Characterization (`↔`):**
for `M > 0`, `0 ≤ ε ≤ 1`, and `0 ≤ γ ≤ 1`, every perturbation `|δ_i| ≤ ε |f_i|` and realized
Higham rounded sum `|flSum - ∑ (f_i + δ_i)| ≤ γ ∑ |f_i + δ_i|` preserves `0 < flSum`
**if and only if** `((ε + γ) / (1 + ε * γ)) * (2 * CS - 1) < 1`. -/
theorem coupled_realized_sharp_iff {s : Finset ι} {f : ι → ℝ} {ε γ : ℝ}
    (hM : 0 < fanMargin s f) (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1) (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1) :
    (∀ (δ : ι → ℝ) (flSum : ℝ),
        AdmissibleRel s f ε δ → HighamSumBound s (fun i => f i + δ i) γ flSum → 0 < flSum) ↔
      ((ε + γ) / (1 + ε * γ)) * (2 * classShare s f - 1) < 1 := by
  have hden : 0 < 1 + ε * γ := by nlinarith
  have hiff_lin :
      ((ε + γ) / (1 + ε * γ)) * (2 * classShare s f - 1) < 1 ↔
        0 < (1 + ε * γ) * fanMargin s f - (ε + γ) * grossMass s f := by
    rw [← kappa_eq_two_classShare_sub_one hM.ne']
    unfold kappa
    rw [div_mul_div_comm, div_lt_one (mul_pos hden hM)]
    constructor <;> intro h <;> linarith
  rw [hiff_lin]
  constructor
  · intro hall
    let δ := adversarialPert f ε
    let flSum := fanMargin s (fun i => f i + δ i) - γ * grossMass s (fun i => f i + δ i)
    have hadm : AdmissibleRel s f ε δ := adversarialPert_admissible s f hε0
    have hfl : HighamSumBound s (fun i => f i + δ i) γ flSum := by
      unfold HighamSumBound
      have hsub : flSum - fanMargin s (fun i => f i + δ i) =
          -(γ * grossMass s (fun i => f i + δ i)) := by dsimp [flSum]; ring
      rw [hsub, abs_neg, abs_of_nonneg (mul_nonneg hγ0 (grossMass_nonneg _ _))]
    have hpos := hall δ flSum hadm hfl
    rwa [show flSum = (1 + ε * γ) * fanMargin s f - (ε + γ) * grossMass s f from
      realized_adversary_sum_eq hε0 hε1] at hpos
  · intro hpos δ flSum hadm hfl
    have hlow := coupled_realized_lower_bound hε0 hε1 hγ0 hγ1 hadm hfl
    linarith

/-- Exact realized-mass boundary zero attainment at `((ε + γ) / (1 + ε * γ)) * (2 * CS - 1) = 1`. -/
theorem coupled_realized_boundary_zero_attained {s : Finset ι} {f : ι → ℝ} {ε γ : ℝ}
    (hM : 0 < fanMargin s f) (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1) (hγ0 : 0 ≤ γ)
    (heq : ((ε + γ) / (1 + ε * γ)) * (2 * classShare s f - 1) = 1) :
    AdmissibleRel s f ε (adversarialPert f ε) ∧
      HighamSumBound s (fun i => f i + adversarialPert f ε i) γ 0 := by
  have hden : 0 < 1 + ε * γ := by nlinarith
  have hzero : (1 + ε * γ) * fanMargin s f - (ε + γ) * grossMass s f = 0 := by
    rw [← kappa_eq_two_classShare_sub_one hM.ne'] at heq
    unfold kappa at heq
    have hmul : ((ε + γ) * grossMass s f) / ((1 + ε * γ) * fanMargin s f) = 1 := by
      simpa [div_mul_div_comm] using heq
    have h1 := (div_eq_one_iff_eq (mul_pos hden hM).ne').mp hmul
    linarith
  have hreal := realized_adversary_sum_eq (s := s) (f := f) (γ := γ) hε0 hε1
  have hmeq : fanMargin s (fun i => f i + adversarialPert f ε i) =
      γ * grossMass s (fun i => f i + adversarialPert f ε i) := by linarith
  refine ⟨adversarialPert_admissible s f hε0, ?_⟩
  unfold HighamSumBound
  rw [zero_sub, abs_neg, hmeq, abs_of_nonneg (mul_nonneg hγ0 (grossMass_nonneg _ _))]

/-- Exact realized-mass strict flip whenever `((ε + γ) / (1 + ε * γ)) * (2 * CS - 1) > 1`. -/
theorem coupled_realized_flips_above {s : Finset ι} {f : ι → ℝ} {ε γ : ℝ}
    (hM : 0 < fanMargin s f) (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1) (hγ0 : 0 ≤ γ)
    (hgt : 1 < ((ε + γ) / (1 + ε * γ)) * (2 * classShare s f - 1)) :
    ∃ flSum : ℝ, AdmissibleRel s f ε (adversarialPert f ε) ∧
      HighamSumBound s (fun i => f i + adversarialPert f ε i) γ flSum ∧ flSum < 0 := by
  have hden : 0 < 1 + ε * γ := by nlinarith
  let δ := adversarialPert f ε
  let flSum := fanMargin s (fun i => f i + δ i) - γ * grossMass s (fun i => f i + δ i)
  refine ⟨flSum, adversarialPert_admissible s f hε0, ?_, ?_⟩
  · unfold HighamSumBound
    have hsub : flSum - fanMargin s (fun i => f i + δ i) =
        -(γ * grossMass s (fun i => f i + δ i)) := by dsimp [flSum]; ring
    rw [hsub, abs_neg, abs_of_nonneg (mul_nonneg hγ0 (grossMass_nonneg _ _))]
  · rw [show flSum = (1 + ε * γ) * fanMargin s f - (ε + γ) * grossMass s f from
      realized_adversary_sum_eq hε0 hε1]
    rw [← kappa_eq_two_classShare_sub_one hM.ne'] at hgt
    unfold kappa at hgt
    have hmul : 1 < ((ε + γ) * grossMass s f) / ((1 + ε * γ) * fanMargin s f) := by
      simpa [div_mul_div_comm] using hgt
    have h1 := (one_lt_div (mul_pos hden hM)).mp hmul
    linarith

end CoupledPerturbationAndRounding

/-! ## 4. Silent `bf16` Cancellation-Injection Flip & Two-Precision Format Separation -/

section SilentFormatFlip

variable {ι : Type*} [DecidableEq ι]

/-- **Silent Cancellation-Injection Rounding Flip (wired to `ControlFlipLaw.cancellation_injection_exact`):**
injecting a balanced opposing pair `(+c, -c)` with `2 * γ * c > M - γ * G` preserves the exact
real margin `M > 0` identically while pushing `γ * (2 * CS' - 1) > 1` and admitting a valid
Higham-bounded floating-point sum that strictly flips sign (`flSum < 0`). -/
theorem cancellation_injection_silent_rounding_flip
    {s : Finset ι} {f g : ι → ℝ} {a b : ι} {c γ : ℝ}
    (ha : a ∉ s) (hb : b ∉ s) (hab : a ≠ b) (hc : 0 < c)
    (hM : 0 < fanMargin s f)
    (hga : g a = c) (hgb : g b = -c) (hgs : ∀ i ∈ s, g i = f i)
    (hdose : fanMargin s f - γ * grossMass s f < 2 * γ * c) :
    let s' := insert a (insert b s)
    fanMargin s' g = fanMargin s f ∧
      1 < γ * (2 * classShare s' g - 1) ∧
      ∃ flSum : ℝ, HighamSumBound s' g γ flSum ∧ flSum < 0 := by
  intro s'
  have hinj := cancellation_injection_exact ha hb hab hc hM hga hgb hgs
  have hM' : fanMargin s' g = fanMargin s f := hinj.1
  have hG' : grossMass s' g = grossMass s f + 2 * c := hinj.2.2.1
  have hM'_pos : 0 < fanMargin s' g := by linarith
  have hgt : 1 < γ * (2 * classShare s' g - 1) := by
    rw [← kappa_eq_two_classShare_sub_one hM'_pos.ne']
    unfold kappa
    rw [hM', hG']
    have hmul : γ * ((grossMass s f + 2 * c) / fanMargin s f) =
        (γ * grossMass s f + 2 * γ * c) / fanMargin s f := by ring
    rw [hmul, one_lt_div hM]
    linarith
  exact ⟨hM', hgt, rounding_only_flip_of_gt hM'_pos hgt⟩

/-- **Two-Precision Format Separation by Balanced Cancellation Injection:**
given ANY two precision rates `0 ≤ γ_fine < γ_coarse` and ANY closing fan `(s, f)` safe in the
finer format (`γ_fine * κ < 1`), there exists an explicit balanced `(+c, -c)` injection leaving
the exact real margin `M > 0` unchanged such that EVERY `γ_fine`-rounded sum stays strictly
positive while a valid `γ_coarse`-rounded sum strictly flips negative. -/
theorem format_separation_by_cancellation_injection
    {s : Finset ι} {f : ι → ℝ} {a b : ι}
    (ha : a ∉ s) (hb : b ∉ s) (hab : a ≠ b)
    (hM : 0 < fanMargin s f)
    {γ_fine γ_coarse : ℝ} (hf0 : 0 ≤ γ_fine) (hfc : γ_fine < γ_coarse)
    (hsafe : γ_fine * kappa s f < 1) :
    ∃ (c : ℝ) (g : ι → ℝ),
      0 < c ∧ g a = c ∧ g b = -c ∧ (∀ i ∈ s, g i = f i) ∧
      let s' := insert a (insert b s)
      fanMargin s' g = fanMargin s f ∧
      (∀ fl_fine : ℝ, HighamSumBound s' g γ_fine fl_fine → 0 < fl_fine) ∧
      (∃ fl_coarse : ℝ, HighamSumBound s' g γ_coarse fl_coarse ∧ fl_coarse < 0) := by
  have hγc : 0 < γ_coarse := lt_of_le_of_lt hf0 hfc
  -- Construct an explicit dose c > 0 inside the open separation window
  have hex_c : ∃ c : ℝ, 0 < c ∧
      fanMargin s f - γ_coarse * grossMass s f < 2 * γ_coarse * c ∧
      γ_fine * (grossMass s f + 2 * c) < fanMargin s f := by
    rcases eq_or_lt_of_le hf0 with rfl | hf_pos
    · refine ⟨max 1 (fanMargin s f / (2 * γ_coarse) + 1), by positivity, ?_, by simpa using hM⟩
      have h1 : fanMargin s f / (2 * γ_coarse) + 1 ≤ max 1 (fanMargin s f / (2 * γ_coarse) + 1) :=
        le_max_right _ _
      have h2 : fanMargin s f < 2 * γ_coarse * max 1 (fanMargin s f / (2 * γ_coarse) + 1) := by
        have hmul : 2 * γ_coarse * (fanMargin s f / (2 * γ_coarse) + 1) =
            fanMargin s f + 2 * γ_coarse := by field_simp [hγc.ne']
        nlinarith [mul_le_mul_of_nonneg_left h1 (by positivity : (0 : ℝ) ≤ 2 * γ_coarse)]
      nlinarith [grossMass_nonneg s f]
    · have hG_lt : grossMass s f < fanMargin s f / γ_fine := by
        unfold kappa at hsafe
        have h1 : γ_fine * grossMass s f / fanMargin s f < 1 := by
          simpa [mul_div_assoc] using hsafe
        have h2 := (div_lt_one hM).mp h1
        exact (lt_div_iff₀ hf_pos).mpr (by linarith)
      let lo : ℝ := max 0 ((fanMargin s f / γ_coarse - grossMass s f) / 2)
      let hi : ℝ := (fanMargin s f / γ_fine - grossMass s f) / 2
      have hdiv_lt : fanMargin s f / γ_coarse < fanMargin s f / γ_fine :=
        div_lt_div_of_pos_left hM hf_pos hfc
      have hlo_lt_hi : lo < hi := by
        dsimp [lo, hi]
        rw [max_lt_iff]
        exact ⟨by linarith, by linarith⟩
      let c : ℝ := (lo + hi) / 2
      have hc_lo : lo < c := by dsimp [c]; linarith
      have hc_hi : c < hi := by dsimp [c]; linarith
      have hc_pos : 0 < c := lt_of_le_of_lt (le_max_left _ _) hc_lo
      have hc_coarse : (fanMargin s f / γ_coarse - grossMass s f) / 2 < c :=
        lt_of_le_of_lt (le_max_right _ _) hc_lo
      refine ⟨c, hc_pos, ?_, ?_⟩
      · have h1 : fanMargin s f / γ_coarse - grossMass s f < 2 * c := by linarith
        have h2 : fanMargin s f - γ_coarse * grossMass s f < 2 * γ_coarse * c := by
          have := mul_lt_mul_of_pos_left h1 hγc
          rw [mul_sub, mul_div_cancel₀ _ hγc.ne'] at this
          linarith
        exact h2
      · have h1 : grossMass s f + 2 * c < fanMargin s f / γ_fine := by dsimp [hi] at hc_hi; linarith
        have := mul_lt_mul_of_pos_left h1 hf_pos
        rwa [mul_div_cancel₀ _ hf_pos.ne'] at this
  obtain ⟨c, hc, hdose_c, hsafe_f⟩ := hex_c
  let g : ι → ℝ := fun i => if i = a then c else if i = b then -c else f i
  have hga : g a = c := by simp [g]
  have hgb : g b = -c := by simp [g, Ne.symm hab]
  have hgs : ∀ i ∈ s, g i = f i := by
    intro i hi
    have hia : i ≠ a := fun h => ha (h ▸ hi)
    have hib : i ≠ b := fun h => hb (h ▸ hi)
    simp [g, hia, hib]
  have hflip := cancellation_injection_silent_rounding_flip ha hb hab hc hM hga hgb hgs hdose_c
  have hinj := cancellation_injection_exact ha hb hab hc hM hga hgb hgs
  refine ⟨c, g, hc, hga, hgb, hgs, hflip.1, ?_, hflip.2.2⟩
  intro fl_fine hfl_fine
  have hM'_pos : 0 < fanMargin (insert a (insert b s)) g := by linarith [hflip.1]
  have hcond_f : γ_fine * (2 * classShare (insert a (insert b s)) g - 1) < 1 := by
    rw [← kappa_eq_two_classShare_sub_one hM'_pos.ne']
    unfold kappa
    rw [hinj.1, hinj.2.2.1]
    have hmul : γ_fine * ((grossMass s f + 2 * c) / fanMargin s f) =
        γ_fine * (grossMass s f + 2 * c) / fanMargin s f := by ring
    rw [hmul, div_lt_one hM]
    exact hsafe_f
  exact rounding_only_safe_margin hM'_pos hcond_f hfl_fine

/-- IEEE-754 `bfloat16` unit roundoff `u_bf16 = 2⁻⁸`. -/
noncomputable def uBf16 : ℝ := (2 : ℝ) ^ (-8 : ℤ)

/-- IEEE-754 `binary32` (`fp32`) unit roundoff `u_fp32 = 2⁻²⁴`. -/
noncomputable def uFp32 : ℝ := (2 : ℝ) ^ (-24 : ℤ)

/-- **Concrete `bf16` vs `fp32` Silent Cancellation-Flip Theorem:**
for any summation depth `N ≥ 1` with `N * u_bf16 < 1` and any closing fan safe under `fp32`
(`γ_N(u_fp32) * κ < 1`), there exists a balanced `(+c, -c)` injection preserving the exact real
margin `M > 0`. Every value permitted by the binary32 error envelope stays positive, and
there exists a negative real value inside the bfloat16 error envelope. Attainment on a particular
rounded tree requires a separate evaluation. -/
theorem bf16_vs_fp32_silent_flip
    {s : Finset ι} {f : ι → ℝ} {a b : ι}
    (ha : a ∉ s) (hb : b ∉ s) (hab : a ≠ b)
    (hM : 0 < fanMargin s f) {N : ℕ} (hN : 0 < N) (hNbf : (N : ℝ) * uBf16 < 1)
    (hsafe : highamGamma N uFp32 * kappa s f < 1) :
    ∃ (c : ℝ) (g : ι → ℝ),
      0 < c ∧ g a = c ∧ g b = -c ∧ (∀ i ∈ s, g i = f i) ∧
      let s' := insert a (insert b s)
      fanMargin s' g = fanMargin s f ∧
      (∀ fl_fp32 : ℝ, HighamSumBound s' g (highamGamma N uFp32) fl_fp32 → 0 < fl_fp32) ∧
      (∃ fl_bf16 : ℝ, HighamSumBound s' g (highamGamma N uBf16) fl_bf16 ∧ fl_bf16 < 0) := by
  have hu_lt : uFp32 < uBf16 := by unfold uFp32 uBf16; norm_num
  have hu_fp32_nn : 0 ≤ uFp32 := by unfold uFp32; norm_num
  have hNfp : (N : ℝ) * uFp32 < 1 := by
    have : (N : ℝ) * uFp32 < (N : ℝ) * uBf16 :=
      mul_lt_mul_of_pos_left hu_lt (Nat.cast_pos.mpr hN)
    linarith
  exact format_separation_by_cancellation_injection ha hb hab hM
    (highamGamma_nonneg hu_fp32_nn hNfp)
    (highamGamma_strictMono_u hN hu_lt hNbf)
    hsafe

end SilentFormatFlip

end ExactNumerics.IEEE754.FloatCancellationFlipLaw
