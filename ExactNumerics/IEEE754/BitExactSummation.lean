import Mathlib
import VerificationKernel.Kernel.Numerics.Binary32Bridge
import ExactNumerics.IEEE754.FloatCancellationFlipLaw
import ExactNumerics.IEEE754.BitExactStandardModel
import VerificationKernel.Kernel.Numerics.RoundedTreeDecision

/-!
# Error-free transformations and bit-exact summation trees in every binary format

Consequences of `ExactNumerics.IEEE754.BitExactStandardModel`, the sharp standard model of the kernel
rounding `FloatFormat.roundMag` (ties to even on the tick grid, unbounded exponent,
`u = 2^-(m+1)` with `m = F.mantissaBits`), for every binary format at once:

* **Error-free transformations.** For representable `a`, `b` the rounding error
  `a + b - rn (a + b)` is itself representable (`rep_add_err`; Bohlender–Walter–Kornerup–Matula,
  ARITH 1991; Boldo–Daumas, ARITH 2003), and Dekker's Fast2Sum is exact when `|b| ≤ |a|`
  (`fast2sum`; Dekker, Numer. Math. 18, 1971): with `s = rn (a + b)`, `z = rn (s - a) = s - a` and
  `rn (b - z) = a + b - s`. The ordering cannot be dropped (`fp4_fast2sum_needs_order`). The
  branch-free six-rounding TwoSum (Møller 1965; Knuth, TAOCP vol. 2, Sect. 4.2.2) is exact with no
  ordering (`two_sum`), through Dekker's lemma and Sterbenz's lemma (`sterbenz`).
* **The kernel adder.** Every stored word value is representable (`representable_ticks`), so a
  successful `FloatFormat.add?` obeys the sharp standard model, the min property and the
  representable-error property in every format (`add?_standard_model`).
* **Bit-exact trees are standard-model traces.** For every `SumTree ℤ` the bit-exact evaluation
  `flTree` (exact leaves, each node the signed round-to-nearest-even of the exact sum of its two
  children) is a `RoundedEval (u/(1+u))` trace (`flTree_roundedEval`). This discharges the
  rounding hypothesis of `FloatCancellationFlipLaw.roundedEval_higham_bound` and
  `tree_rounding_safe_margin` for every real RNE reduction order (`flTree_higham_bound`,
  `flTree_safe_margin`), and `u/(1+u)` is the least rate that holds for every tree
  (`flTree_roundedEval_iff`).
* **The Lange–Rump bound, bit-exact.** `(2^(m+1) + 1) * |flTree t - Σ t| ≤ (n - 1) * Σ |t_i|` for
  every tree with `n` leaves, with no restriction on `n` and no `O(u^2)` term (`flTree_rump_bound`).
  This is Rump's `(n - 1) u` bound (BIT 52, 2012, recursive summation; every evaluation order in
  the later work surveyed by Lange–Rump, BIT 57, 2017, whose estimates rest on the min property
  `rn_add_min`), here in the sharper form `(n - 1) u/(1+u)`, by a Lange–Rump-style case split.
  The leaves may be any integer ticks, not only representable ones. Equality holds at `n = 2`
  (`flTree_rump_bound_attained`); sharpness for `n ≥ 3` is not claimed.
* **binary32.** `|project x - x| ≤ |x| / (2^24 + 1)` for every tick value `x = z / 2^149` whose
  rounding is finite (`binary32_project_relErr`); without that premise the projection saturates
  and the bound fails at `x = 2^128` (`binary32_project_relErr_needs_finite`).

SCOPE AND WHAT IS NOT CLAIMED. Leaves and operands are integers in ticks; there is no overflow
except through binary32's finite-range premise; rounding is ties-to-even. Not claimed: real
(off-grid) leaves, overflow of `add?` (its `none` outcomes), any statement about a particular
device's reduction order beyond "every binary tree", and sharpness of the Lange–Rump constant
for three or more leaves.

Machine-checked, `0 sorry`, standard axioms only (`propext`, `Classical.choice`, `Quot.sound`); NO DATA / `law` extent.
-/

namespace ExactNumerics.IEEE754.BitExactSummation

open VerificationKernel.Kernel
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open VerificationKernel.Foundations.Numerics.FloatCancellationFlipLaw
open VerificationKernel.Foundations.Numerics.BitExactStandardModel
open VerificationKernel.Foundations.Numerics.BitExactSummation
open ExactNumerics.IEEE754.FixedFanFlipCore
open ExactNumerics.IEEE754.FloatCancellationFlipLaw
open ExactNumerics.IEEE754.BitExactStandardModel

section ErrorFree

variable (F : FloatFormat)

/-- **The rounding error of an addition is representable** (the error-free transformation behind
TwoSum): for representable `a`, `b`, `a + b - rn (a + b)` is representable. -/
theorem rep_add_err {a b : ℤ} (ha : Representable F a) (hb : Representable F b) :
    Representable F (a + b - rn F (a + b)) := by
  wlog hab : b.natAbs ≤ a.natAbs generalizing a b
  · have := this hb ha (by omega)
    rwa [add_comm b a] at this
  have hgb : F.step b.natAbs ∣ b.natAbs := (rep_iff F b).1 hb
  have hga : F.step b.natAbs ∣ a.natAbs := (step_dvd_step F hab).trans ((rep_iff F a).1 ha)
  have hsum : F.step b.natAbs ∣ (a + b).natAbs :=
    Int.ofNat_dvd_left.1 (dvd_add (Int.ofNat_dvd_left.2 hga) (Int.ofNat_dvd_left.2 hgb))
  have hrnd : F.step b.natAbs ∣ (rn F (a + b)).natAbs := by
    rw [natAbs_rn]
    exact F.roundMag_preserves_grid hsum
  have hge : F.step b.natAbs ∣ (a + b - rn F (a + b)).natAbs :=
    Int.ofNat_dvd_left.1 (dvd_sub (Int.ofNat_dvd_left.2 hsum) (Int.ofNat_dvd_left.2 hrnd))
  have hle : (a + b - rn F (a + b)).natAbs ≤ b.natAbs := by
    have h := rn_add_min F ha hb
    have h2 : |a + b - rn F (a + b)| ≤ |b| := by
      rw [abs_sub_comm]; exact h.trans (min_le_right _ _)
    rw [Int.abs_eq_natAbs, Int.abs_eq_natAbs] at h2
    exact_mod_cast h2
  have hlt := lt_pow_mul_step F b.natAbs
  obtain ⟨E, hE⟩ := hge
  have hE' : E < 2 ^ (F.mantissaBits + 1) := by
    by_contra hc
    have h3 : 2 ^ (F.mantissaBits + 1) * F.step b.natAbs ≤ E * F.step b.natAbs :=
      Nat.mul_le_mul_right _ (not_lt.mp hc)
    rw [mul_comm E] at h3
    omega
  unfold Representable
  rw [hE, mul_comm]
  exact roundMag_small_mul_pow F hE' _

/-- Dekker's lemma, same signs: `A ≤ RN(A + B)` and `RN(A + B) - A` is representable when
`B ≤ A`. -/
theorem dekker_same {A B : ℕ} (hA : F.roundMag A = A) (hBA : B ≤ A) :
    A ≤ F.roundMag (A + B) ∧
      F.roundMag (F.roundMag (A + B) - A) = F.roundMag (A + B) - A := by
  have h1 : A ≤ F.roundMag (A + B) := by
    have := roundMag_mono F (show A ≤ A + B by omega); rwa [hA] at this
  have h2 : F.roundMag (A + B) ≤ 2 * A := by
    have := roundMag_mono F (show A + B ≤ A * 2 ^ 1 by omega)
    rw [F.roundMag_scale, hA] at this
    omega
  refine ⟨h1, ?_⟩
  have hg1 : F.step A ∣ A := (roundMag_eq_self_iff F A).1 hA
  have hg2 : F.step A ∣ F.roundMag (A + B) :=
    (step_dvd_step F (by omega)).trans (F.step_dvd_roundMag _)
  obtain ⟨E, hE⟩ : F.step A ∣ F.roundMag (A + B) - A := Nat.dvd_sub hg2 hg1
  have hlt := lt_pow_mul_step F A
  have hE' : E < 2 ^ (F.mantissaBits + 1) := by
    by_contra hc
    have h3 : 2 ^ (F.mantissaBits + 1) * F.step A ≤ E * F.step A :=
      Nat.mul_le_mul_right _ (not_lt.mp hc)
    rw [mul_comm E] at h3
    omega
  rw [hE, mul_comm]
  exact roundMag_small_mul_pow F hE' _

/-- Dekker's lemma, opposite signs: `A - RN(A - B)` is representable when `B ≤ A`, both
representable. -/
theorem dekker_opp {A B : ℕ} (hA : F.roundMag A = A) (hB : F.roundMag B = B) (hBA : B ≤ A) :
    F.roundMag (A - B) ≤ A ∧
      F.roundMag (A - F.roundMag (A - B)) = A - F.roundMag (A - B) := by
  have h1 : F.roundMag (A - B) ≤ A := by
    have := roundMag_mono F (show A - B ≤ A by omega); rwa [hA] at this
  refine ⟨h1, ?_⟩
  by_cases hex : F.step (A - B) ∣ A - B
  · rw [F.roundMag_exact hex, show A - (A - B) = B by omega, hB]
  · have hgB : F.step B ∣ B := (roundMag_eq_self_iff F B).1 hB
    have hgA : F.step B ∣ A := (step_dvd_step F hBA).trans ((roundMag_eq_self_iff F A).1 hA)
    have hgx : F.step B ∣ A - B := Nat.dvd_sub hgA hgB
    have hlt2 : 2 * F.step B ≤ F.step (A - B) := by
      have hsh : F.shift B < F.shift (A - B) := by
        by_contra hc
        exact hex ((pow_dvd_pow 2 (not_lt.mp hc)).trans hgx)
      unfold FloatFormat.step
      rw [← pow_succ']
      exact Nat.pow_le_pow_right (by norm_num) hsh
    have hhA : F.step (A - B) ∣ A :=
      (step_dvd_step F (by omega)).trans ((roundMag_eq_self_iff F A).1 hA)
    have hhs : F.step (A - B) ∣ F.roundMag (A - B) := F.step_dvd_roundMag _
    obtain ⟨E, hE⟩ : F.step (A - B) ∣ A - F.roundMag (A - B) := Nat.dvd_sub hhA hhs
    have hnear := F.roundMag_near (A - B)
    have hBlt := lt_pow_mul_step F B
    have hm1 : 2 ^ (F.mantissaBits + 1) * F.step B ≤ 2 ^ F.mantissaBits * F.step (A - B) :=
      calc 2 ^ (F.mantissaBits + 1) * F.step B = 2 ^ F.mantissaBits * (2 * F.step B) := by ring
        _ ≤ 2 ^ F.mantissaBits * F.step (A - B) := Nat.mul_le_mul_left _ hlt2
    have h6 : F.step (A - B) ≤ 2 ^ F.mantissaBits * F.step (A - B) :=
      Nat.le_mul_of_pos_left _ (by positivity)
    have hE' : E < 2 ^ (F.mantissaBits + 1) := by
      by_contra hc
      have h3 : 2 ^ (F.mantissaBits + 1) * F.step (A - B) ≤ E * F.step (A - B) :=
        Nat.mul_le_mul_right _ (not_lt.mp hc)
      have h4 : 2 ^ (F.mantissaBits + 1) * F.step (A - B) =
          2 * (2 ^ F.mantissaBits * F.step (A - B)) := by ring
      rw [mul_comm E] at h3
      omega
    rw [hE, mul_comm]
    exact roundMag_small_mul_pow F hE' _

/-- **Dekker's lemma.** For representable `a`, `b` with `|b| ≤ |a|`, `rn (a + b) - a` is
representable. -/
theorem rep_rn_add_sub {a b : ℤ} (ha : Representable F a) (hb : Representable F b)
    (hab : b.natAbs ≤ a.natAbs) :
    Representable F (rn F (a + b) - a) := by
  wlog h0 : 0 ≤ a generalizing a b
  · have h := this (a := -a) (b := -b) ((rep_neg_iff F a).2 ha) ((rep_neg_iff F b).2 hb)
      (by simpa using hab) (by omega)
    rw [show -a + -b = -(a + b) by ring, rn_neg,
      show -rn F (a + b) - -a = -(rn F (a + b) - a) by ring, rep_neg_iff] at h
    exact h
  obtain ⟨A, rfl⟩ : ∃ A : ℕ, a = A := ⟨a.natAbs, by omega⟩
  have hA : F.roundMag A = A := by simpa [Representable] using ha
  rcases le_or_gt 0 b with hb0 | hb0
  · obtain ⟨B, rfl⟩ : ∃ B : ℕ, b = B := ⟨b.natAbs, by omega⟩
    have hBA : B ≤ A := by simpa using hab
    obtain ⟨h1, h3⟩ := dekker_same F hA hBA
    rw [show (A : ℤ) + B = ((A + B : ℕ) : ℤ) by push_cast; ring,
      rn_of_nonneg F (z := ((A + B : ℕ) : ℤ)) (by positivity)]
    unfold Representable
    have : (((F.roundMag ((A + B : ℕ) : ℤ).natAbs : ℕ) : ℤ) - A).natAbs =
        F.roundMag (A + B) - A := by
      rw [Int.natAbs_natCast]
      omega
    rw [this, h3]
  · obtain ⟨B, hB⟩ : ∃ B : ℕ, b = -(B : ℤ) := ⟨b.natAbs, by omega⟩
    subst hB
    have hBA : B ≤ A := by simpa using hab
    have hB : F.roundMag B = B := by simpa [Representable] using hb
    obtain ⟨h1, h3⟩ := dekker_opp F hA hB hBA
    rw [show (A : ℤ) + -(B : ℤ) = ((A - B : ℕ) : ℤ) by push_cast [Nat.cast_sub hBA]; ring,
      rn_of_nonneg F (z := ((A - B : ℕ) : ℤ)) (by positivity)]
    unfold Representable
    have : (((F.roundMag ((A - B : ℕ) : ℤ).natAbs : ℕ) : ℤ) - A).natAbs =
        A - F.roundMag (A - B) := by
      rw [Int.natAbs_natCast]
      omega
    rw [this, h3]

/-- **Fast2Sum is exact** (Dekker 1971). For representable `a`, `b` with `|b| ≤ |a|` and
`s = rn (a + b)`: `rn (s - a) = s - a` and `rn (b - rn (s - a)) = a + b - s`, so `s` plus the
computed tail is `a + b` exactly. -/
theorem fast2sum {a b : ℤ} (ha : Representable F a) (hb : Representable F b)
    (hab : b.natAbs ≤ a.natAbs) :
    rn F (rn F (a + b) - a) = rn F (a + b) - a ∧
      rn F (b - rn F (rn F (a + b) - a)) = a + b - rn F (a + b) := by
  have hz : rn F (rn F (a + b) - a) = rn F (a + b) - a := rn_of_rep F (rep_rn_add_sub F ha hb hab)
  refine ⟨hz, ?_⟩
  rw [hz, show b - (rn F (a + b) - a) = a + b - rn F (a + b) by ring]
  exact rn_of_rep F (rep_add_err F ha hb)

/-- **Sterbenz's lemma** (Sterbenz 1974), for every format: for representable `B ≤ A ≤ 2 B`,
`A - B` is representable. (The F01 swarm lane's scratch `F01-C6` proves it for stored words; this
form on representable magnitudes is the helper the TwoSum proof needs.) -/
theorem sterbenz {A B : ℕ} (hA : F.roundMag A = A) (hB : F.roundMag B = B) (hBA : B ≤ A)
    (hA2 : A ≤ 2 * B) : F.roundMag (A - B) = A - B := by
  have hgB : F.step B ∣ B := (roundMag_eq_self_iff F B).1 hB
  have hgA : F.step B ∣ A := (step_dvd_step F hBA).trans ((roundMag_eq_self_iff F A).1 hA)
  obtain ⟨E, hE⟩ : F.step B ∣ A - B := Nat.dvd_sub hgA hgB
  have hlt := lt_pow_mul_step F B
  have hE' : E < 2 ^ (F.mantissaBits + 1) := by
    by_contra hc
    have h3 : 2 ^ (F.mantissaBits + 1) * F.step B ≤ E * F.step B :=
      Nat.mul_le_mul_right _ (not_lt.mp hc)
    rw [mul_comm E] at h3
    omega
  rw [hE, mul_comm]
  exact roundMag_small_mul_pow F hE' _

/-- The branch-free TwoSum tail (Møller 1965; Knuth, TAOCP vol. 2, Sect. 4.2.2): six roundings, no
comparison: `s = rn (a + b)`, `a' = rn (s - b)`, `b' = rn (s - a')`, and the tail
`rn (rn (a - a') + rn (b - b'))`. -/
def twoSumTail (a b : ℤ) : ℤ :=
  let s := rn F (a + b)
  let a' := rn F (s - b)
  let b' := rn F (s - a')
  rn F (rn F (a - a') + rn F (b - b'))

/-- **TwoSum is exact**, in every binary format and with no ordering of the operands: for
representable `a`, `b` the six-rounding tail is the exact error `a + b - rn (a + b)`. -/
theorem two_sum {a b : ℤ} (ha : Representable F a) (hb : Representable F b) :
    twoSumTail F a b = a + b - rn F (a + b) := by
  have he := rep_add_err F ha hb
  simp only [twoSumTail]
  rcases le_total a.natAbs b.natAbs with hab | hab
  · have h1 : rn F (rn F (a + b) - b) = rn F (a + b) - b := by
      have := rep_rn_add_sub F hb ha hab
      rw [add_comm b a] at this
      exact rn_of_rep F this
    rw [h1, show rn F (a + b) - (rn F (a + b) - b) = b by ring, rn_of_rep F hb, sub_self,
      show a - (rn F (a + b) - b) = a + b - rn F (a + b) by ring, rn_of_rep F he,
      rn_of_rep F (rep_zero F), add_zero, rn_of_rep F he]
  · generalize hs : rn F (a + b) = s at he ⊢
    have hrs : Representable F s := hs ▸ rep_rn F _
    have hemin : |s - (a + b)| ≤ min |a| |b| := hs ▸ rn_add_min F ha hb
    have hB : Representable F (rn F (s - b) - a) := by
      have hne : Representable F (-(a + b - s)) := (rep_neg_iff F _).2 he
      have hle : (-(a + b - s)).natAbs ≤ a.natAbs := by
        have h3 : |s - (a + b)| ≤ |a| := hemin.trans (min_le_left _ _)
        rw [Int.abs_eq_natAbs, Int.abs_eq_natAbs] at h3
        have h2 : (-(a + b - s)).natAbs = (s - (a + b)).natAbs := by omega
        rw [h2]
        exact_mod_cast h3
      have h4 := rep_rn_add_sub F ha hne hle
      rwa [show a + -(a + b - s) = s - b by ring] at h4
    have hδa : rn F (a - rn F (s - b)) = a - rn F (s - b) := by
      apply rn_of_rep
      rw [show a - rn F (s - b) = -(rn F (s - b) - a) by ring]
      exact (rep_neg_iff F _).2 hB
    have hA : Representable F (s - rn F (s - b)) := by
      rcases le_or_gt b.natAbs s.natAbs with hbs | hbs
      · have h4 := rep_rn_add_sub F hrs ((rep_neg_iff F b).2 hb) (by simpa using hbs)
        rw [show s + -b = s - b by ring] at h4
        rw [show s - rn F (s - b) = -(rn F (s - b) - s) by ring]
        exact (rep_neg_iff F _).2 h4
      · have hbR : F.roundMag b.natAbs = b.natAbs := hb
        have haR : F.roundMag a.natAbs = a.natAbs := ha
        have hlt : (a + b).natAbs < b.natAbs := by
          by_contra hc
          have h5 := roundMag_mono F (not_lt.mp hc)
          rw [hbR] at h5
          have h6 : s.natAbs = F.roundMag (a + b).natAbs := by rw [← hs, natAbs_rn]
          omega
        have hexact : Representable F (a + b) := by
          have hst := sterbenz F haR hbR hab (by omega)
          have h7 : (a + b).natAbs = a.natAbs - b.natAbs := by omega
          show F.roundMag (a + b).natAbs = (a + b).natAbs
          rw [h7]
          exact hst
        have hs' : s = a + b := by rw [← hs]; exact rn_of_rep F hexact
        rw [hs', show a + b - b = a by ring, rn_of_rep F ha, show a + b - a = b by ring]
        exact hb
    have hε : Representable F (s - b - rn F (s - b)) := by
      have h8 := rep_add_err F hrs ((rep_neg_iff F b).2 hb)
      rwa [show s + -b = s - b by ring] at h8
    have hδb : rn F (b - (s - rn F (s - b))) = b - (s - rn F (s - b)) := by
      apply rn_of_rep
      rw [show b - (s - rn F (s - b)) = -(s - b - rn F (s - b)) by ring]
      exact (rep_neg_iff F _).2 hε
    rw [rn_of_rep F hA, hδb, hδa,
      show a - rn F (s - b) + (b - (s - rn F (s - b))) = a + b - s by ring]
    exact rn_of_rep F he

/-- TwoSum's pair is an exact split: `rn (a + b) + twoSumTail a b = a + b`. -/
theorem two_sum_split {a b : ℤ} (ha : Representable F a) (hb : Representable F b) :
    rn F (a + b) + twoSumTail F a b = a + b := by
  rw [two_sum F ha hb]
  ring

end ErrorFree

section KernelAdder

variable (F : FloatFormat)

/-- Every stored word's value is representable: a significand below `2^(m+1)` times a power of
two. -/
theorem representable_ticks (w : ℕ) : Representable F (F.ticks w) := by
  show F.roundMag (F.ticks w).natAbs = (F.ticks w).natAbs
  rw [FloatFormat.natAbs_ticks]
  exact roundMag_small_mul_pow F (F.significand_lt w) _

/-- A successful `FloatFormat.add?` returns `rn` of the exact sum of the two word values. -/
theorem add?_eq_rn {finite : ℕ → Prop} [DecidablePred finite] {maxMag a b : ℕ} {z : ℤ}
    (hz : F.add? finite maxMag a b = some z) : z = rn F (F.ticks a + F.ticks b) := by
  unfold FloatFormat.add? at hz
  split at hz <;> simp only [reduceCtorEq] at hz
  split at hz <;> simp only [Option.some.injEq, reduceCtorEq] at hz
  subst z
  rfl

/-- **The kernel adder obeys the sharp standard model, in every format.** A successful
`FloatFormat.add?` errs by at most `u/(1+u)` of the exact sum and by at most the smaller operand,
and its error is itself a representable value. -/
theorem add?_standard_model {finite : ℕ → Prop} [DecidablePred finite] {maxMag a b : ℕ} {z : ℤ}
    (hz : F.add? finite maxMag a b = some z) :
    (2 ^ (F.mantissaBits + 1) + 1 : ℤ) * |z - (F.ticks a + F.ticks b)| ≤ |F.ticks a + F.ticks b| ∧
      |z - (F.ticks a + F.ticks b)| ≤ min |F.ticks a| |F.ticks b| ∧
      Representable F (F.ticks a + F.ticks b - z) := by
  rw [add?_eq_rn F hz]
  exact ⟨rn_relErr F _, rn_add_min F (representable_ticks F a) (representable_ticks F b),
    rep_add_err F (representable_ticks F a) (representable_ticks F b)⟩

end KernelAdder

section Trees

/-- The exact integer sum of the leaves. -/
def intSum : SumTree ℤ → ℤ
  | .leaf z => z
  | .add l r => intSum l + intSum r

theorem exactSum_toRealTree : ∀ t : SumTree ℤ, (toRealTree t).exactSum = (intSum t : ℝ)
  | .leaf _ => rfl
  | .add l r => by
    simp only [toRealTree, SumTree.exactSum, intSum, exactSum_toRealTree l,
      exactSum_toRealTree r, Int.cast_add]

/-- A trace at a rate is a trace at every larger rate. -/
theorem roundedEval_mono_rate {u u' : ℝ} (huu : u ≤ u') :
    ∀ {t : SumTree ℝ} {v : ℝ}, RoundedEval u t v → RoundedEval u' t v
  | _, _, .leaf x => .leaf x
  | _, _, .add hl hr hfl =>
    .add (roundedEval_mono_rate huu hl) (roundedEval_mono_rate huu hr)
      (hfl.trans (mul_le_mul_of_nonneg_right huu (abs_nonneg _)))

/-- The two-leaf tie tree `2^(m+1) + 1`. -/
def tieTree (F : FloatFormat) : SumTree ℤ := .add (.leaf (2 ^ (F.mantissaBits + 1))) (.leaf 1)

theorem flTree_tieTree (F : FloatFormat) : flTree F (tieTree F) = 2 ^ (F.mantissaBits + 1) := by
  show rn F (2 ^ (F.mantissaBits + 1) + 1) = 2 ^ (F.mantissaBits + 1)
  rw [rn_of_nonneg F (z := 2 ^ (F.mantissaBits + 1) + 1) (by positivity)]
  have h : ((2 : ℤ) ^ (F.mantissaBits + 1) + 1).natAbs = 2 ^ (F.mantissaBits + 1) + 1 := by
    have := Int.natAbs_natCast (2 ^ (F.mantissaBits + 1) + 1)
    push_cast at this
    exact this
  rw [h, roundMag_tie_base F]
  norm_cast

theorem toRealTree_tieTree (F : FloatFormat) :
    toRealTree (tieTree F) = .add (.leaf ((2 : ℝ) ^ (F.mantissaBits + 1))) (.leaf 1) := by
  simp [toRealTree, tieTree]

/-- A `RoundedEval` trace of the tie tree needs rate at least `u/(1+u)`. -/
theorem tieTree_rate_le (F : FloatFormat) {u : ℝ}
    (h : RoundedEval u (toRealTree (tieTree F)) ((flTree F (tieTree F) : ℤ) : ℝ)) :
    1 / ((2 : ℝ) ^ (F.mantissaBits + 1) + 1) ≤ u := by
  rw [toRealTree_tieTree, flTree_tieTree] at h
  generalize hv : (((2 ^ (F.mantissaBits + 1) : ℤ)) : ℝ) = v at h
  cases h with
  | add hl hr hfl =>
    cases hl
    cases hr
    have hpos : (0 : ℝ) < (2 : ℝ) ^ (F.mantissaBits + 1) + 1 := by positivity
    push_cast at hv
    subst hv
    rw [show (2 : ℝ) ^ (F.mantissaBits + 1) - ((2 : ℝ) ^ (F.mantissaBits + 1) + 1) = -1 by ring,
      abs_neg, abs_one, abs_of_pos hpos] at hfl
    rw [div_le_iff₀ hpos]
    linarith

/-- **The rate `u/(1+u)` is optimal**: every bit-exact tree evaluation is a `RoundedEval u` trace
exactly when `1 / (2^(m+1) + 1) ≤ u`. -/
theorem flTree_roundedEval_iff (F : FloatFormat) (u : ℝ) :
    (∀ t : SumTree ℤ, RoundedEval u (toRealTree t) ((flTree F t : ℤ) : ℝ)) ↔
      1 / ((2 : ℝ) ^ (F.mantissaBits + 1) + 1) ≤ u :=
  ⟨fun h => tieTree_rate_le F (h (tieTree F)),
    fun hu t => roundedEval_mono_rate hu (flTree_roundedEval F t)⟩

/-- **Higham's bound for real RNE reductions**: `|flTree t - Σ t| ≤ γ_depth(u/(1+u)) * Σ |t_i|` for
every tree and every binary format, whenever `depth * u/(1+u) < 1`. -/
theorem flTree_higham_bound (F : FloatFormat) (t : SumTree ℤ)
    (hdu : (t.depth : ℝ) * (1 / ((2 : ℝ) ^ (F.mantissaBits + 1) + 1)) < 1) :
    |((flTree F t : ℤ) : ℝ) - (intSum t : ℝ)| ≤
      highamGamma t.depth (1 / ((2 : ℝ) ^ (F.mantissaBits + 1) + 1)) * (toRealTree t).absSum := by
  have h := roundedEval_higham_bound (by positivity) (t := toRealTree t)
    (by rwa [depth_toRealTree]) (flTree_roundedEval F t)
  rwa [depth_toRealTree, exactSum_toRealTree] at h

end Trees

section Rump

/-- The number of leaves. -/
def leafCount : SumTree ℤ → ℕ
  | .leaf _ => 1
  | .add l r => leafCount l + leafCount r

/-- The sum of the leaf magnitudes. -/
def absSumNat : SumTree ℤ → ℕ
  | .leaf z => z.natAbs
  | .add l r => absSumNat l + absSumNat r

theorem leafCount_pos : ∀ t : SumTree ℤ, 0 < leafCount t
  | .leaf _ => Nat.one_pos
  | .add l _ => Nat.add_pos_left (leafCount_pos l) _

theorem natAbs_intSum_le : ∀ t : SumTree ℤ, (intSum t).natAbs ≤ absSumNat t
  | .leaf _ => le_rfl
  | .add l r => by
    have hl := natAbs_intSum_le l
    have hr := natAbs_intSum_le r
    simp only [intSum, absSumNat]
    omega

theorem absSum_toRealTree : ∀ t : SumTree ℤ, (toRealTree t).absSum = (absSumNat t : ℝ)
  | .leaf z => by simp [toRealTree, SumTree.absSum, absSumNat]
  | .add l r => by
    simp only [toRealTree, SumTree.absSum, absSumNat, absSum_toRealTree l, absSum_toRealTree r,
      Nat.cast_add]

/-- An inner node's value is representable. -/
theorem rep_flTree_of_one_lt (F : FloatFormat) :
    ∀ t : SumTree ℤ, 1 < leafCount t → Representable F (flTree F t)
  | .leaf _, h => by simp [leafCount] at h
  | .add _ _, _ => rep_rn F _

/-- The Lange–Rump step when the right block is small (`K * AR < AL`): use the min property. -/
theorem rump_half {K a b AL AR δ X Y : ℕ} (hK : 0 < K) (hKX : K * X ≤ K * AL + a * AL)
    (hKY : K * Y ≤ K * AR + b * AR) (h1 : K * δ ≤ X + Y) (hδY : 0 < a → δ ≤ Y)
    (hsmall : K * AR < AL) : K * δ ≤ b * AL + AL + (a * AR + AR) := by
  have hARK : AR ≤ K * AR := Nat.le_mul_of_pos_left AR hK
  have hbA : b * AR ≤ b * AL := Nat.mul_le_mul_left b (by omega)
  rcases Nat.eq_zero_or_pos a with ha | ha
  · subst ha
    have hX : X ≤ AL := Nat.le_of_mul_le_mul_left (by simpa using hKX) hK
    have hbK : b * AL ≤ K * (b * AL) := Nat.le_mul_of_pos_left _ hK
    have hY : Y ≤ AR + b * AL := by
      apply Nat.le_of_mul_le_mul_left _ hK
      rw [mul_add]
      omega
    simp only [zero_mul, zero_add]
    omega
  · have hδ := hδY ha
    have e1 : K * δ ≤ K * Y := Nat.mul_le_mul_left K hδ
    omega

/-- The Lange–Rump step when the two blocks are comparable: use the relative error. -/
theorem rump_mid {K a b AL AR δ X Y : ℕ} (hK : 0 < K) (hKX : K * X ≤ K * AL + a * AL)
    (hKY : K * Y ≤ K * AR + b * AR) (h1 : K * δ ≤ X + Y) (hA1 : AL ≤ K * AR)
    (hA2 : AR ≤ K * AL) : K * δ ≤ b * AL + AL + (a * AR + AR) := by
  have hX : X ≤ AL + a * AR := by
    apply Nat.le_of_mul_le_mul_left _ hK
    have e3 : a * AL ≤ a * (K * AR) := Nat.mul_le_mul_left a hA1
    have e4 : a * (K * AR) = K * (a * AR) := by ring
    rw [mul_add]
    omega
  have hY : Y ≤ AR + b * AL := by
    apply Nat.le_of_mul_le_mul_left _ hK
    have e3 : b * AR ≤ b * (K * AL) := Nat.mul_le_mul_left b hA2
    have e4 : b * (K * AL) = K * (b * AL) := by ring
    rw [mul_add]
    omega
  omega

/-- The node inequality `K δ ≤ (b + 1) AL + (a + 1) AR` of the Lange–Rump induction. -/
theorem rump_step {K a b AL AR δ X Y : ℕ} (hK : 0 < K) (hKX : K * X ≤ K * AL + a * AL)
    (hKY : K * Y ≤ K * AR + b * AR) (h1 : K * δ ≤ X + Y) (hδY : 0 < a → δ ≤ Y)
    (hδX : 0 < b → δ ≤ X) : K * δ ≤ b * AL + AL + (a * AR + AR) := by
  rcases lt_or_ge (K * AR) AL with hs | hs
  · exact rump_half hK hKX hKY h1 hδY hs
  rcases lt_or_ge (K * AL) AR with hs' | hs'
  · have := rump_half hK hKY hKX (by omega) hδX hs'
    omega
  exact rump_mid hK hKX hKY h1 hs hs'

/-- **The Lange–Rump bound, bit-exact, every order.** For every tree with `n` leaves (any integer
ticks), `(2^(m+1) + 1) * |flTree t - Σ t| ≤ (n - 1) * Σ |t_i|`: no `O(u^2)` term and no restriction
on `n`. -/
theorem flTree_rump_bound (F : FloatFormat) :
    ∀ t : SumTree ℤ, (2 ^ (F.mantissaBits + 1) + 1) * (flTree F t - intSum t).natAbs ≤
      (leafCount t - 1) * absSumNat t
  | .leaf z => by simp [flTree, intSum]
  | .add l r => by
    have ihl := flTree_rump_bound F l
    have ihr := flTree_rump_bound F r
    obtain ⟨a, ha⟩ : ∃ a, leafCount l = a + 1 :=
      ⟨leafCount l - 1, by have := leafCount_pos l; omega⟩
    obtain ⟨b, hb⟩ : ∃ b, leafCount r = b + 1 :=
      ⟨leafCount r - 1, by have := leafCount_pos r; omega⟩
    have hδY : 0 < a → (rn F (flTree F l + flTree F r) - (flTree F l + flTree F r)).natAbs ≤
        (flTree F r).natAbs := fun ha0 => by
      have h := rn_nearest F (rep_flTree_of_one_lt F l (by omega)) (flTree F l + flTree F r)
      rw [show flTree F l - (flTree F l + flTree F r) = -flTree F r by ring, abs_neg,
        Int.abs_eq_natAbs, Int.abs_eq_natAbs] at h
      exact_mod_cast h
    have hδX : 0 < b → (rn F (flTree F l + flTree F r) - (flTree F l + flTree F r)).natAbs ≤
        (flTree F l).natAbs := fun hb0 => by
      have h := rn_nearest F (rep_flTree_of_one_lt F r (by omega)) (flTree F l + flTree F r)
      rw [show flTree F r - (flTree F l + flTree F r) = -flTree F l by ring, abs_neg,
        Int.abs_eq_natAbs, Int.abs_eq_natAbs] at h
      exact_mod_cast h
    have hrel : (2 ^ (F.mantissaBits + 1) + 1) *
        (rn F (flTree F l + flTree F r) - (flTree F l + flTree F r)).natAbs ≤
          (flTree F l + flTree F r).natAbs := by
      have h := roundMag_relErr_sharp F (flTree F l + flTree F r).natAbs
      rwa [← natAbs_rn_sub] at h
    have hsl := natAbs_intSum_le l
    have hsr := natAbs_intSum_le r
    simp only [flTree, intSum, leafCount, absSumNat]
    rw [ha, hb, show a + 1 + (b + 1) - 1 = a + b + 1 by omega]
    rw [ha, Nat.add_sub_cancel] at ihl
    rw [hb, Nat.add_sub_cancel] at ihr
    generalize 2 ^ (F.mantissaBits + 1) + 1 = K at ihl ihr hrel ⊢
    generalize rn F (flTree F l + flTree F r) = w at hδY hδX hrel ⊢
    generalize flTree F l = x at ihl hδY hδX hrel ⊢
    generalize flTree F r = y at ihr hδY hδX hrel ⊢
    generalize intSum l = sl at ihl hsl ⊢
    generalize intSum r = sr at ihr hsr ⊢
    generalize absSumNat l = AL at ihl hsl ⊢
    generalize absSumNat r = AR at ihr hsr ⊢
    rcases Nat.eq_zero_or_pos K with hK | hK
    · subst hK; simp
    have hKX : K * x.natAbs ≤ K * AL + a * AL := by
      have e1 : x.natAbs ≤ sl.natAbs + (x - sl).natAbs := by omega
      have e2 : K * x.natAbs ≤ K * sl.natAbs + K * (x - sl).natAbs := by
        rw [← mul_add]; exact Nat.mul_le_mul_left K e1
      have e3 : K * sl.natAbs ≤ K * AL := Nat.mul_le_mul_left K hsl
      omega
    have hKY : K * y.natAbs ≤ K * AR + b * AR := by
      have e1 : y.natAbs ≤ sr.natAbs + (y - sr).natAbs := by omega
      have e2 : K * y.natAbs ≤ K * sr.natAbs + K * (y - sr).natAbs := by
        rw [← mul_add]; exact Nat.mul_le_mul_left K e1
      have e3 : K * sr.natAbs ≤ K * AR := Nat.mul_le_mul_left K hsr
      omega
    have h1 : K * (w - (x + y)).natAbs ≤ x.natAbs + y.natAbs := by
      have : (x + y).natAbs ≤ x.natAbs + y.natAbs := by omega
      omega
    have hδ := rump_step hK hKX hKY h1 hδY hδX
    have hE : (w - (sl + sr)).natAbs ≤
        (w - (x + y)).natAbs + (x - sl).natAbs + (y - sr).natAbs := by
      omega
    have hKE : K * (w - (sl + sr)).natAbs ≤
        K * (w - (x + y)).natAbs + K * (x - sl).natAbs + K * (y - sr).natAbs := by
      rw [← mul_add, ← mul_add]; exact Nat.mul_le_mul_left K hE
    have hexp : (a + b + 1) * (AL + AR) = b * AL + AL + (a * AR + AR) + a * AL + b * AR := by
      ring
    rw [hexp]
    omega

/-- The Lange–Rump bound over the reals: `|flTree t - Σ t| ≤ (n - 1) * u/(1+u) * Σ |t_i|`. -/
theorem flTree_rump_bound_real (F : FloatFormat) (t : SumTree ℤ) :
    |((flTree F t : ℤ) : ℝ) - (intSum t : ℝ)| ≤
      ((leafCount t : ℝ) - 1) * (1 / ((2 : ℝ) ^ (F.mantissaBits + 1) + 1)) *
        (toRealTree t).absSum := by
  have h := flTree_rump_bound F t
  have hn := leafCount_pos t
  have hpos : (0 : ℝ) < (2 : ℝ) ^ (F.mantissaBits + 1) + 1 := by positivity
  have h' : ((2 : ℝ) ^ (F.mantissaBits + 1) + 1) * |((flTree F t : ℤ) : ℝ) - (intSum t : ℝ)| ≤
      ((leafCount t : ℝ) - 1) * (absSumNat t : ℝ) := by
    have hc : (((leafCount t - 1 : ℕ)) : ℝ) = (leafCount t : ℝ) - 1 := by
      rw [Nat.cast_sub (by omega), Nat.cast_one]
    rw [← hc]
    have : ((((2 ^ (F.mantissaBits + 1) + 1) * (flTree F t - intSum t).natAbs : ℕ)) : ℝ) ≤
        (((leafCount t - 1) * absSumNat t : ℕ) : ℝ) := by exact_mod_cast h
    push_cast at this
    rw [Nat.cast_natAbs, Int.cast_abs, Int.cast_sub] at this
    exact this
  rw [absSum_toRealTree, mul_comm ((leafCount t : ℝ) - 1), mul_assoc, div_mul_eq_mul_div,
    one_mul, le_div_iff₀ hpos]
  linarith [h']

/-- The Lange–Rump bound is attained at two leaves, in every format (the tie tree). -/
theorem flTree_rump_bound_attained (F : FloatFormat) :
    (2 ^ (F.mantissaBits + 1) + 1) * (flTree F (tieTree F) - intSum (tieTree F)).natAbs =
      (leafCount (tieTree F) - 1) * absSumNat (tieTree F) := by
  rw [flTree_tieTree]
  simp only [tieTree, intSum, leafCount, absSumNat]
  have h1 : ((2 : ℤ) ^ (F.mantissaBits + 1) - (2 ^ (F.mantissaBits + 1) + 1)).natAbs = 1 := by
    rw [show (2 : ℤ) ^ (F.mantissaBits + 1) - (2 ^ (F.mantissaBits + 1) + 1) = -1 by ring]
    rfl
  have h2 : ((2 : ℤ) ^ (F.mantissaBits + 1)).natAbs = 2 ^ (F.mantissaBits + 1) := by
    have := Int.natAbs_natCast (2 ^ (F.mantissaBits + 1))
    push_cast at this
    exact this
  rw [h1, h2]
  simp

end Rump

section Binary32Corollary

end Binary32Corollary

section Witnesses

open FloatFormat

/-- The error-free transformation, non-vacuous (`6 + (-1) ↦ 4`, error `1`) and needing its
premise: `69` is not representable and `69 + 0 ↦ 64` leaves the error `5`, which is not
representable at `m = 1`. -/
theorem fp4_add_err_planted :
    Representable fp4_e2m1 (6 + -1 - rn fp4_e2m1 (6 + -1)) ∧
      ¬ Representable fp4_e2m1 69 ∧ ¬ Representable fp4_e2m1 (69 + 0 - rn fp4_e2m1 (69 + 0)) := by
  decide

/-- Fast2Sum non-vacuous: `a = 6`, `b = -1` meet its premises and both conclusions. -/
theorem fp4_fast2sum_witness :
    Representable fp4_e2m1 6 ∧ Representable fp4_e2m1 (-1) ∧ (-1 : ℤ).natAbs ≤ (6 : ℤ).natAbs ∧
      rn fp4_e2m1 (rn fp4_e2m1 (6 + -1) - 6) = rn fp4_e2m1 (6 + -1) - 6 ∧
      rn fp4_e2m1 (-1 - rn fp4_e2m1 (rn fp4_e2m1 (6 + -1) - 6)) =
        6 + -1 - rn fp4_e2m1 (6 + -1) := by
  decide

/-- Fast2Sum needs `|b| ≤ |a|`: at `a = -768`, `b = -1024` (both representable at `m = 1`) both
conclusions fail. -/
theorem fp4_fast2sum_needs_order :
    Representable fp4_e2m1 (-768) ∧ Representable fp4_e2m1 (-1024) ∧
      rn fp4_e2m1 (rn fp4_e2m1 (-768 + -1024) - -768) ≠ rn fp4_e2m1 (-768 + -1024) - -768 ∧
      rn fp4_e2m1 (-1024 - rn fp4_e2m1 (rn fp4_e2m1 (-768 + -1024) - -768)) ≠
        -768 + -1024 - rn fp4_e2m1 (-768 + -1024) := by
  decide

/-- The planted tree `4 + 1` at fp4 E2M1: it evaluates to `4` (a tie to even), and it is not a
`RoundedEval` trace at the lower rate `1/6 = 1/(2^(m+1) + 2)`. -/
theorem fp4_tree_planted :
    flTree fp4_e2m1 (tieTree fp4_e2m1) = 4 ∧
      ¬ RoundedEval (1 / 6) (toRealTree (tieTree fp4_e2m1))
        ((flTree fp4_e2m1 (tieTree fp4_e2m1) : ℤ) : ℝ) := by
  refine ⟨by decide, fun h => ?_⟩
  have := tieTree_rate_le fp4_e2m1 h
  norm_num [fp4_e2m1] at this

/-- The depth premise of `flTree_higham_bound` is met by the tie tree. -/
theorem fp4_higham_witness :
    ((tieTree fp4_e2m1).depth : ℝ) * (1 / ((2 : ℝ) ^ (fp4_e2m1.mantissaBits + 1) + 1)) < 1 := by
  norm_num [tieTree, SumTree.depth, fp4_e2m1]

/-- The kernel adder at fp4 E2M1: words `5` (value `3`, `6` ticks) and `1` (`1` tick) add to the
tie `7`, which goes up to `8` (odd quotient); the error `1` equals the smaller operand. -/
theorem fp4_add?_witness :
    fp4_e2m1.add? fp4E2M1Finite fp4E2M1MaxMag 5 1 = some 8 ∧ fp4_e2m1.ticks 5 = 6 ∧
      fp4_e2m1.ticks 1 = 1 := by
  decide

/-- TwoSum non-vacuous where its second rounding is inexact (`6 + 3 ↦ 8`, `rn (8 - 3) = 4 ≠ 5`,
tail `1`), exact where Fast2Sum fails (`a = -768`, `b = -1024`), and needing representable inputs
(`0 + (-5)` with `-5` not representable: tail `-2`, true error `-1`). -/
theorem fp4_two_sum_planted :
    twoSumTail fp4_e2m1 6 3 = 6 + 3 - rn fp4_e2m1 (6 + 3) ∧
      rn fp4_e2m1 (rn fp4_e2m1 (6 + 3) - 3) ≠ rn fp4_e2m1 (6 + 3) - 3 ∧
      twoSumTail fp4_e2m1 (-768) (-1024) = -768 + -1024 - rn fp4_e2m1 (-768 + -1024) ∧
      ¬ Representable fp4_e2m1 (-5) ∧
      twoSumTail fp4_e2m1 0 (-5) ≠ 0 + -5 - rn fp4_e2m1 (0 + -5) := by
  decide

/-- All premises of `flTree_safe_margin` hold at once for the tie tree realizing the fan
`(4, 1)`. -/
theorem fp4_safe_margin_witness :
    let f : Fin 2 → ℝ := ![4, 1]
    ((tieTree fp4_e2m1).depth : ℝ) * (1 / ((2 : ℝ) ^ (fp4_e2m1.mantissaBits + 1) + 1)) < 1 ∧
      (toRealTree (tieTree fp4_e2m1)).exactSum = fanMargin Finset.univ f ∧
      (toRealTree (tieTree fp4_e2m1)).absSum = grossMass Finset.univ f ∧
      0 < fanMargin Finset.univ f ∧
      highamGamma (tieTree fp4_e2m1).depth (1 / ((2 : ℝ) ^ (fp4_e2m1.mantissaBits + 1) + 1)) *
        (2 * classShare Finset.univ f - 1) < 1 ∧
      flTree fp4_e2m1 (tieTree fp4_e2m1) = 4 := by
  intro f
  refine ⟨fp4_higham_witness, ?_, ?_, ?_, ?_, by decide⟩
  · rw [toRealTree_tieTree]
    simp [f, fanMargin, SumTree.exactSum, Fin.sum_univ_two, fp4_e2m1]
    norm_num
  · rw [toRealTree_tieTree]
    simp [f, grossMass, SumTree.absSum, Fin.sum_univ_two, fp4_e2m1]
    norm_num
  · simp [f, fanMargin, Fin.sum_univ_two]
    norm_num
  · simp [f, classShare, posMass, fanMargin, highamGamma, tieTree, SumTree.depth,
      Fin.sum_univ_two, fp4_e2m1]
    norm_num

/-- binary32 non-vacuous and attained: `z = 2^24 + 1` has a finite rounding and meets the bound with
equality. -/
theorem binary32_relErr_witness :
    Binary32.roundMag (2 ^ 24 + 1 : ℤ).natAbs ≤ (2 ^ 24 - 1) * 2 ^ 253 ∧
      |Binary32.project ((((2 ^ 24 + 1 : ℤ)) : ℝ) / 2 ^ 149) - (((2 ^ 24 + 1 : ℤ)) : ℝ) / 2 ^ 149| =
        ((2 : ℝ) ^ 24 + 1)⁻¹ * |(((2 ^ 24 + 1 : ℤ)) : ℝ) / 2 ^ 149| := by
  have hR : Binary32.roundMag (2 ^ 24 + 1 : ℤ).natAbs = 2 ^ 24 := by decide
  refine ⟨by rw [hR]; norm_num, ?_⟩
  rw [Binary32.project_int_eq_round _ (by rw [hR]; norm_num), hR]
  have hneg : decide ((2 ^ 24 + 1 : ℤ) < 0) = false := by decide
  rw [hneg]
  simp only [Binary32.signedMagnitude]
  norm_num

end Witnesses

end ExactNumerics.IEEE754.BitExactSummation
