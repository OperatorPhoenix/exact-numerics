import Mathlib

/-!
# Gauge-Breaking Finite-Precision Decision Stability, Zero-Shift Strict Reversal & Leader-Midpoint Optimality

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) formalization of how exact real translation-gauge symmetries break under
floating-point rounding:

1. **Exact Real Translation-Gauge Invariance (`GB1`):**
   - `gaugeShift` (`z ↦ z + c · 1`) and `linearGaugeShift` (`W ↦ W + 1 · μᵀ`).
   - `gauge_shift_preserves_margins` and `linear_gauge_shift_preserves_dot_margins`: exact score
     differences `(W h)_i - (W h)_j` are invariant for every `μ`; when `∑ μ_r h_r = 0`, even the
     individual exact scores are unchanged.
2. **Monotone Grid Rounding: Tight `ulp > m` Collapse & No Scalar Reversal (`GB2`):**
   - `roundToGrid step x`: nearest integer multiple of grid spacing `step > 0`
     (`⌊x / step + 1/2⌋ * step`).
   - `roundToGrid_monotone` and `scalar_rounding_cannot_strictly_reverse`: single-step scalar
     rounding is monotone, so it can collapse a strict lead to a tie (`0`) but can NEVER strictly
     reverse it.
   - `centered_gauge_preserves_strict_margin`: in the leader-midpoint gauge `c₀ = -(z₁ + z₂) / 2`,
     any grid spacing `step < m` preserves strict separation.
   - `gauge_shift_collapses_margin_at_ulp_gt_m`: tight threshold `m < step` (for IEEE-754 binade
     `ulp = 2^{e+1-p} = 2 · 2^e · u`, equivalently `2^e > m / (2u)`): shifting into the Voronoi cell
     of `y = k * step` collapses `m > 0` to exact `0`.
   - `bfloat16_minus_100_margin_collapse_witness`: exact witness at `z = (0.15, -0.15)` (`m = 0.30`),
     `c = -100`, `step = 1/2` (`bfloat16` ULP on `[64, 128)`).
3. **Zero-Shift Gauge (`μᵀ h = 0`) Inner-Product Strict Argmax Reversal (`GB3`):**
   - `bf16BinadeRound` / `bf16BinadeAdd`: exact binade round-to-nearest on `[0, 2048)` matching
     IEEE-754 `bfloat16` (`ulp = 8` on `[1024, 2048)`, half-ULP `= 4`).
   - `zero_shift_gauge_strict_argmax_reversal_witness`: for `h = ![1,1,1,1]`, `w₁ = ![0,3,3,0]`,
     `w₂ = ![0,0,5,0]`, `μ = ![1024,0,0,-1024]`, we have `μᵀ h = 0` (exact logits unchanged:
     `6 > 5`), zero rounding ties (`1024 + 3 → 1024`, `1024 + 5 → 1032`), yet left-to-right
     `bfloat16` accumulation yields `0` vs. `8` — a strict argmax reversal (`0 < 8`).
4. **Leader-Midpoint Optimality vs. Unweighted Mean-Centering Counterexample (`GB4`):**
   - `leader_midpoint_minimizes_max_abs`: `c* = -(z₁ + z₂) / 2` uniquely achieves the global
     minimum `|z₁ - z₂| / 2 ≤ max |z₁ + c| |z₂ + c|` over all `c ∈ ℝ`.
   - `mean_centering_outlier_erases_margin_witness`: on `w = ![1/8, -1/8, -300]` (`mean = -100`),
     original `bfloat16` keeps exact margin `1/4 > 0`, whereas unweighted mean-centering shifts
     the leaders to `100 ± 1/8` where both collapse to `100` (`0` margin) under `ulp = 1/2`.
-/

set_option autoImplicit false

namespace ExactNumerics.ChartStability.GaugeBreakingDecisionStability

open scoped BigOperators
open Finset

/-! ## Section 1: Exact Real Translation-Gauge Invariance (`GB1`) -/

/-- Scalar translation-gauge shift `z ↦ z + c · 1`. -/
def gaugeShift {V : Type*} (z : V → ℝ) (c : ℝ) : V → ℝ :=
  fun i => z i + c

/-- Row-constant linear-head gauge shift `W ↦ W + 1 · μᵀ`. -/
def linearGaugeShift {V d : Type*} (W : V → d → ℝ) (μ : d → ℝ) : V → d → ℝ :=
  fun i r => W i r + μ r

/-- **Exact Scalar Gauge Invariance (`GB1a`):**
    Adding any constant `c ∈ ℝ` to every score leaves all pairwise score differences and strict
    orderings identically unchanged. -/
theorem gauge_shift_preserves_margins {V : Type*} (z : V → ℝ) (c : ℝ) (i j : V) :
    (gaugeShift z c i - gaugeShift z c j = z i - z j) ∧
    (gaugeShift z c j < gaugeShift z c i ↔ z j < z i) := by
  unfold gaugeShift
  constructor
  · ring
  · constructor <;> intro h <;> linarith

/-- **Exact Linear-Head Gauge Invariance (`GB1b`):**
    Adding a common vector `μ` to every row of `W` shifts every dot product by `∑ r, μ r * h r`,
    leaving all exact pairwise margins invariant (and leaving individual logits invariant whenever
    `∑ r, μ r * h r = 0`). -/
theorem linear_gauge_shift_preserves_dot_margins {V d : Type*} [Fintype d]
    (W : V → d → ℝ) (μ h : d → ℝ) (i j : V) :
    ((∑ r : d, linearGaugeShift W μ i r * h r) =
      (∑ r : d, W i r * h r) + ∑ r : d, μ r * h r) ∧
    ((∑ r : d, linearGaugeShift W μ i r * h r) - (∑ r : d, linearGaugeShift W μ j r * h r) =
      (∑ r : d, W i r * h r) - (∑ r : d, W j r * h r)) := by
  have hrow : ∀ k : V,
      (∑ r : d, linearGaugeShift W μ k r * h r) =
      (∑ r : d, W k r * h r) + ∑ r : d, μ r * h r := by
    intro k
    unfold linearGaugeShift
    simp only [add_mul, Finset.sum_add_distrib]
  refine ⟨hrow i, ?_⟩
  rw [hrow i, hrow j]
  ring

/-! ## Section 2: Monotone Grid Rounding, Tight `ulp > m` Collapse & No Scalar Reversal (`GB2`) -/

/-- Round `x` to the nearest integer multiple of grid spacing `step > 0`
    (`⌊x / step + 1/2⌋ * step`, exact binade ULP rounding away from ties). -/
noncomputable def roundToGrid (step x : ℝ) : ℝ :=
  (⌊x / step + 1 / 2⌋ : ℝ) * step

/-- **Monotonicity of Single-Step Scalar Grid Rounding (`GB2a`):**
    For any `step > 0`, `roundToGrid step` is monotone (`x ≤ y → roundToGrid step x ≤ roundToGrid step y`). -/
theorem roundToGrid_monotone {step x y : ℝ} (hstep : 0 < step) (hxy : x ≤ y) :
    roundToGrid step x ≤ roundToGrid step y := by
  unfold roundToGrid
  have hdiv : x / step + 1 / 2 ≤ y / step + 1 / 2 := by
    have := div_le_div_of_nonneg_right hxy hstep.le
    linarith
  have hfl : (⌊x / step + 1 / 2⌋ : ℝ) ≤ (⌊y / step + 1 / 2⌋ : ℝ) := by
    exact_mod_cast Int.floor_mono hdiv
  exact mul_le_mul_of_nonneg_right hfl hstep.le

/-- **Scalar Rounding Cannot Strictly Reverse a Lead (`GB2b`):**
    Because `roundToGrid step` is monotone, rounding shifted scores once can collapse `z₂ < z₁`
    to a tie (`=`), never strictly reverse it (`roundToGrid step (z₁ + c) < roundToGrid step (z₂ + c)`). -/
theorem scalar_rounding_cannot_strictly_reverse {step z₁ z₂ c : ℝ}
    (hstep : 0 < step) (hlead : z₂ < z₁) :
    ¬ (roundToGrid step (z₁ + c) < roundToGrid step (z₂ + c)) := by
  exact not_lt.mpr (roundToGrid_monotone hstep (by linarith))

/-- **Centered Leader-Midpoint Gauge Preserves Strict Separation (`GB2c`):**
    In the leader-midpoint gauge `c₀ = -(z₁ + z₂) / 2` (`±m/2`), any grid spacing `step < m`
    strictly preserves `roundToGrid step (z₂ + c₀) < roundToGrid step (z₁ + c₀)`. -/
theorem centered_gauge_preserves_strict_margin {step z₁ z₂ : ℝ}
    (hstep : 0 < step) (hfine : step < z₁ - z₂) :
    let c₀ : ℝ := -(z₁ + z₂) / 2
    roundToGrid step (z₂ + c₀) < roundToGrid step (z₁ + c₀) := by
  intro c₀
  unfold roundToGrid
  have h1 : (z₁ + c₀) / step + 1 / 2 = (z₁ - z₂) / (2 * step) + 1 / 2 := by
    dsimp only [c₀]; field_simp; ring
  have h2 : (z₂ + c₀) / step + 1 / 2 = -((z₁ - z₂) / (2 * step)) + 1 / 2 := by
    dsimp only [c₀]; field_simp; ring
  have hhalf : 1 / 2 < (z₁ - z₂) / (2 * step) := by
    rw [div_lt_div_iff₀ (by norm_num : (0 : ℝ) < 2) (by linarith)]
    linarith
  have hhi : (1 : ℝ) < (z₁ + c₀) / step + 1 / 2 := by rw [h1]; linarith
  have hlo : (z₂ + c₀) / step + 1 / 2 < (0 : ℝ) := by rw [h2]; linarith
  have hk1 : (1 : ℤ) ≤ ⌊(z₁ + c₀) / step + 1 / 2⌋ := Int.le_floor.mpr (by exact_mod_cast hhi.le)
  have hk2 : ⌊(z₂ + c₀) / step + 1 / 2⌋ < (0 : ℤ) := Int.floor_lt.mpr (by exact_mod_cast hlo)
  have hlt_int : (⌊(z₂ + c₀) / step + 1 / 2⌋ : ℝ) < (⌊(z₁ + c₀) / step + 1 / 2⌋ : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le hk2 (by omega : (0 : ℤ) ≤ ⌊(z₁ + c₀) / step + 1 / 2⌋))
  exact mul_lt_mul_of_pos_right hlt_int hstep

/-- **Tight Gauge-Induced Margin Collapse (`GB2d`, `ulp > m`):**
    Whenever grid spacing strictly exceeds the exact margin (`z₁ - z₂ < step`), shifting `(z₁, z₂)`
    into the Voronoi cell of any grid point `y = k * step` via `c = y - (z₁ + z₂) / 2` collapses
    BOTH scores to `y`, destroying `100%` of the margin (`0`). -/
theorem gauge_shift_collapses_margin_at_ulp_gt_m {step z₁ z₂ : ℝ} (k : ℤ)
    (hstep : 0 < step) (hm : 0 < z₁ - z₂) (hulp : z₁ - z₂ < step) :
    let y : ℝ := (k : ℝ) * step
    let c : ℝ := y - (z₁ + z₂) / 2
    roundToGrid step (z₁ + c) = y ∧
    roundToGrid step (z₂ + c) = y ∧
    roundToGrid step (z₁ + c) - roundToGrid step (z₂ + c) = 0 := by
  intro y c
  have hhalf : (z₁ - z₂) / (2 * step) < 1 / 2 := by
    rw [div_lt_div_iff₀ (by linarith) (by norm_num : (0 : ℝ) < 2)]
    linarith
  have hpos : 0 < (z₁ - z₂) / (2 * step) := div_pos hm (by linarith)
  have harg1 : (z₁ + c) / step + 1 / 2 = (k : ℝ) + ((z₁ - z₂) / (2 * step) + 1 / 2) := by
    dsimp only [c, y]; field_simp; ring
  have harg2 : (z₂ + c) / step + 1 / 2 = (k : ℝ) + (1 / 2 - (z₁ - z₂) / (2 * step)) := by
    dsimp only [c, y]; field_simp; ring
  have hfl1 : ⌊(z₁ + c) / step + 1 / 2⌋ = k := by
    rw [harg1, Int.floor_eq_iff]; constructor <;> linarith
  have hfl2 : ⌊(z₂ + c) / step + 1 / 2⌋ = k := by
    rw [harg2, Int.floor_eq_iff]; constructor <;> linarith
  have hr1 : roundToGrid step (z₁ + c) = y := by unfold roundToGrid; rw [hfl1]
  have hr2 : roundToGrid step (z₂ + c) = y := by unfold roundToGrid; rw [hfl2]
  exact ⟨hr1, hr2, by rw [hr1, hr2, sub_self]⟩

/-- **Concrete `bfloat16` (`c = -100`, `ulp = 1/2`) Margin Collapse Witness (`GB2e`):**
    At `z = (3/20, -3/20)` (`m = 0.30`), centered rounding (`step = 1/1024`) preserves strict
    separation, while gauge shift `c = -100` (`step = 1/2` on `[64, 128)`) collapses both to `-100`. -/
theorem bfloat16_minus_100_margin_collapse_witness :
    let z₁ : ℝ := 3 / 20
    let z₂ : ℝ := -3 / 20
    roundToGrid (1 / 1024) z₂ < roundToGrid (1 / 1024) z₁ ∧
    roundToGrid (1 / 2) (z₁ - 100) = -100 ∧
    roundToGrid (1 / 2) (z₂ - 100) = -100 := by
  intro z₁ z₂
  have hcen : roundToGrid (1 / 1024) z₂ < roundToGrid (1 / 1024) z₁ := by
    have h := centered_gauge_preserves_strict_margin (step := 1 / 1024) (z₁ := z₁) (z₂ := z₂)
      (by norm_num) (by dsimp only [z₁, z₂]; norm_num)
    have hz : -(z₁ + z₂) / 2 = 0 := by dsimp only [z₁, z₂]; ring
    dsimp only at h
    rw [hz, add_zero, add_zero] at h
    exact h
  have hcol := gauge_shift_collapses_margin_at_ulp_gt_m (step := 1 / 2) (z₁ := z₁) (z₂ := z₂) (-200)
    (by norm_num) (by dsimp only [z₁, z₂]; norm_num) (by dsimp only [z₁, z₂]; norm_num)
  have hy : ((-200 : ℤ) : ℝ) * (1 / 2 : ℝ) = -100 := by norm_num
  have hc : (-100 : ℝ) - (z₁ + z₂) / 2 = -100 := by dsimp only [z₁, z₂]; ring
  dsimp only at hcol
  rw [hy, hc] at hcol
  refine ⟨hcen, ?_, ?_⟩
  · simpa [sub_eq_add_neg] using hcol.1
  · simpa [sub_eq_add_neg] using hcol.2.1

/-! ## Section 3: Zero-Shift Gauge (`μᵀ h = 0`) Inner-Product Strict Argmax Reversal (`GB3`) -/

/-- Exact binade grid spacing matching IEEE-754 `bfloat16` (`p = 8`) on `[0, 2048)`
    (`ulp = 8` on `[1024, 2048)`, exact integer arithmetic on small values `< 128`). -/
noncomputable def bf16BinadeRound (x : ℝ) : ℝ :=
  if 1024 ≤ x then roundToGrid 8 x else x

/-- Left-to-right `bfloat16` binade accumulation of a 4-term inner product on exact inputs. -/
noncomputable def bf16Dot4LTR (w h : Fin 4 → ℝ) : ℝ :=
  bf16BinadeRound
    (bf16BinadeRound
      (bf16BinadeRound (bf16BinadeRound (w 0 * h 0) + w 1 * h 1) + w 2 * h 2) + w 3 * h 3)

/-- **Zero-Shift Gauge Strict Argmax Reversal Witness (`GB3`):**
    Take `h = ![1, 1, 1, 1]`, `w₁ = ![0, 3, 3, 0]`, `w₂ = ![0, 0, 5, 0]`, and common gauge
    `μ = ![1024, 0, 0, -1024]`. Then:
    1. `∑ r, μ r * h r = 0` (exact logits are completely UNCHANGED: `6 > 5`),
    2. Left-to-right `bfloat16` accumulation (`ulp(1024) = 8`, zero ties: `|1027 - 1024| = 3 < 4`,
       `|1029 - 1032| = 3 < 4`) yields **`0` for Row 1 and `8` for Row 2** (`0 < 8`),
       strictly reversing the argmax despite zero change to the ideal logits! -/
theorem zero_shift_gauge_strict_argmax_reversal_witness :
    let h : Fin 4 → ℝ := ![1, 1, 1, 1]
    let w₁ : Fin 4 → ℝ := ![0, 3, 3, 0]
    let w₂ : Fin 4 → ℝ := ![0, 0, 5, 0]
    let μ : Fin 4 → ℝ := ![1024, 0, 0, -1024]
    let w₁' : Fin 4 → ℝ := fun r => w₁ r + μ r
    let w₂' : Fin 4 → ℝ := fun r => w₂ r + μ r
    (∑ r : Fin 4, μ r * h r = 0) ∧
    (∑ r : Fin 4, w₁' r * h r = 6) ∧
    (∑ r : Fin 4, w₂' r * h r = 5) ∧
    (bf16Dot4LTR w₁' h = 0) ∧
    (bf16Dot4LTR w₂' h = 8) ∧
    (bf16Dot4LTR w₁' h < bf16Dot4LTR w₂' h) := by
  intro h w₁ w₂ μ w₁' w₂'
  have hmu : ∑ r : Fin 4, μ r * h r = 0 := by
    simp [Fin.sum_univ_four, μ, h]
  have hex1 : ∑ r : Fin 4, w₁' r * h r = 6 := by
    simp [Fin.sum_univ_four, w₁', w₁, μ, h]; norm_num
  have hex2 : ∑ r : Fin 4, w₂' r * h r = 5 := by
    simp [Fin.sum_univ_four, w₂', w₂, μ, h]
  have hr1024 : roundToGrid 8 1024 = 1024 := by
    unfold roundToGrid
    have hf : ⌊(1024 : ℝ) / 8 + 1 / 2⌋ = 128 := by rw [Int.floor_eq_iff]; norm_num
    rw [hf]; norm_num
  have hr1027 : roundToGrid 8 1027 = 1024 := by
    unfold roundToGrid
    have hf : ⌊(1027 : ℝ) / 8 + 1 / 2⌋ = 128 := by rw [Int.floor_eq_iff]; norm_num
    rw [hf]; norm_num
  have hr1029 : roundToGrid 8 1029 = 1032 := by
    unfold roundToGrid
    have hf : ⌊(1029 : ℝ) / 8 + 1 / 2⌋ = 129 := by rw [Int.floor_eq_iff]; norm_num
    rw [hf]; norm_num
  have hd1 : bf16Dot4LTR w₁' h = 0 := by
    unfold bf16Dot4LTR bf16BinadeRound
    have he0 : w₁' 0 * h 0 = 1024 := by simp [w₁', w₁, μ, h]
    have he1 : w₁' 1 * h 1 = 3 := by simp [w₁', w₁, μ, h]
    have he2 : w₁' 2 * h 2 = 3 := by simp [w₁', w₁, μ, h]
    have he3 : w₁' 3 * h 3 = -1024 := by simp [w₁', w₁, μ, h]
    rw [he0, he1, he2, he3]
    rw [if_pos (by norm_num : (1024 : ℝ) ≤ 1024), hr1024]
    have hs1 : (1024 : ℝ) + 3 = 1027 := by norm_num
    rw [hs1, if_pos (by norm_num : (1024 : ℝ) ≤ 1027), hr1027]
    rw [hs1, if_pos (by norm_num : (1024 : ℝ) ≤ 1027), hr1027]
    have hs3 : (1024 : ℝ) + -1024 = 0 := by norm_num
    rw [hs3, if_neg (by norm_num : ¬ (1024 : ℝ) ≤ 0)]
  have hd2 : bf16Dot4LTR w₂' h = 8 := by
    unfold bf16Dot4LTR bf16BinadeRound
    have he0 : w₂' 0 * h 0 = 1024 := by simp [w₂', w₂, μ, h]
    have he1 : w₂' 1 * h 1 = 0 := by simp [w₂', w₂, μ, h]
    have he2 : w₂' 2 * h 2 = 5 := by simp [w₂', w₂, μ, h]
    have he3 : w₂' 3 * h 3 = -1024 := by simp [w₂', w₂, μ, h]
    rw [he0, he1, he2, he3]
    rw [if_pos (by norm_num : (1024 : ℝ) ≤ 1024), hr1024]
    have hs1 : (1024 : ℝ) + 0 = 1024 := by norm_num
    rw [hs1, if_pos (by norm_num : (1024 : ℝ) ≤ 1024), hr1024]
    have hs2 : (1024 : ℝ) + 5 = 1029 := by norm_num
    rw [hs2, if_pos (by norm_num : (1024 : ℝ) ≤ 1029), hr1029]
    have hs3 : (1032 : ℝ) + -1024 = 8 := by norm_num
    rw [hs3, if_neg (by norm_num : ¬ (1024 : ℝ) ≤ 8)]
  exact ⟨hmu, hex1, hex2, hd1, hd2, by rw [hd1, hd2]; norm_num⟩

/-! ## Section 4: Leader-Midpoint Optimality vs. Unweighted Mean-Centering Counterexample (`GB4`) -/

/-- **Leader-Midpoint Optimality (`GB4a`):**
    Over all gauge shifts `c ∈ ℝ`, the leader midpoint `c* = -(z₁ + z₂) / 2` achieves the exact
    minimum `|z₁ - z₂| / 2` of the leader ULP-governing magnitude `max |z₁ + c| |z₂ + c|`. -/
theorem leader_midpoint_minimizes_max_abs (z₁ z₂ c : ℝ) :
    |z₁ - z₂| / 2 ≤ max |z₁ + c| |z₂ + c| ∧
    max |z₁ + (-(z₁ + z₂) / 2)| |z₂ + (-(z₁ + z₂) / 2)| = |z₁ - z₂| / 2 := by
  constructor
  · have htri : |z₁ - z₂| ≤ |z₁ + c| + |z₂ + c| := by
      have hsub : z₁ - z₂ = (z₁ + c) - (z₂ + c) := by ring
      rw [hsub]
      exact abs_sub (z₁ + c) (z₂ + c)
    have h1 : |z₁ + c| ≤ max |z₁ + c| |z₂ + c| := le_max_left _ _
    have h2 : |z₂ + c| ≤ max |z₁ + c| |z₂ + c| := le_max_right _ _
    linarith
  · have ha : z₁ + -(z₁ + z₂) / 2 = (z₁ - z₂) / 2 := by ring
    have hb : z₂ + -(z₁ + z₂) / 2 = -((z₁ - z₂) / 2) := by ring
    rw [ha, hb, abs_neg, max_self, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]

/-- **Unweighted Mean-Centering Outlier Counterexample (`GB4b`):**
    On `w = ![1/8, -1/8, -300]` (`mean = -100`), original `bfloat16` retains exact margin `1/4 > 0`,
    yet subtracting the unweighted vocabulary mean shifts both leaders to `100 ± 1/8`, where
    `ulp(100) = 1/2` collapses both to `100` (`0` margin). -/
theorem mean_centering_outlier_erases_margin_witness :
    let w : Fin 3 → ℝ := ![1 / 8, -1 / 8, -300]
    let μ : ℝ := (∑ i : Fin 3, w i) / 3
    μ = -100 ∧
    roundToGrid (1 / 1024) (w 0) - roundToGrid (1 / 1024) (w 1) = 1 / 4 ∧
    roundToGrid (1 / 2) (w 0 - μ) = 100 ∧
    roundToGrid (1 / 2) (w 1 - μ) = 100 ∧
    roundToGrid (1 / 2) (w 0 - μ) - roundToGrid (1 / 2) (w 1 - μ) = 0 := by
  intro w μ
  have hmu : μ = -100 := by
    dsimp only [μ, w]; simp [Fin.sum_univ_three]; norm_num
  have hw0 : w 0 = 1 / 8 := rfl
  have hw1 : w 1 = -1 / 8 := rfl
  have ho0 : roundToGrid (1 / 1024) (w 0) = 1 / 8 := by
    unfold roundToGrid; rw [hw0]
    have hf : ⌊(1 / 8 : ℝ) / (1 / 1024) + 1 / 2⌋ = 128 := by rw [Int.floor_eq_iff]; norm_num
    rw [hf]; norm_num
  have ho1 : roundToGrid (1 / 1024) (w 1) = -1 / 8 := by
    unfold roundToGrid; rw [hw1]
    have hf : ⌊(-1 / 8 : ℝ) / (1 / 1024) + 1 / 2⌋ = -128 := by rw [Int.floor_eq_iff]; norm_num
    rw [hf]; norm_num
  have hc0 : roundToGrid (1 / 2) (w 0 - μ) = 100 := by
    unfold roundToGrid; rw [hw0, hmu]
    have hf : ⌊((1 / 8 : ℝ) - -100) / (1 / 2) + 1 / 2⌋ = 200 := by rw [Int.floor_eq_iff]; norm_num
    rw [hf]; norm_num
  have hc1 : roundToGrid (1 / 2) (w 1 - μ) = 100 := by
    unfold roundToGrid; rw [hw1, hmu]
    have hf : ⌊((-1 / 8 : ℝ) - -100) / (1 / 2) + 1 / 2⌋ = 200 := by rw [Int.floor_eq_iff]; norm_num
    rw [hf]; norm_num
  exact ⟨hmu, by rw [ho0, ho1]; norm_num, hc0, hc1, by rw [hc0, hc1, sub_self]⟩

end ExactNumerics.ChartStability.GaugeBreakingDecisionStability
