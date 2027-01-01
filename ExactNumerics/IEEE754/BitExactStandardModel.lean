import Mathlib
import VerificationKernel.Kernel.Numerics.DoubleRounding
import VerificationKernel.Kernel.Numerics.SignedTickRounding

/-!
# Sharp bit-exact standard model for every binary floating-point format

For a `FloatFormat` `F` with `m = F.mantissaBits` stored fraction bits, the kernel rounding
`F.roundMag` (`VerificationKernel.Kernel/Numerics/FloatFormat.lean`: ties to even on natural magnitudes in
ticks, the least subnormal, with an unbounded exponent) is IEEE 754 round-to-nearest-even on the
tick grid. With the unit roundoff `u = 2^-(m+1)` this module proves, for every format at once
(binary32, bfloat16, fp8 E4M3, fp4 E2M1, ...):

* (i) **the sharp relative error** `(2^(m+1) + 1) * |roundMag n - n| ≤ n`, that is
  `|RN(x) - x| ≤ u/(1+u) * |x|` (Jeannerod–Rump, *On relative errors of floating-point
  operations: optimal bounds and applications*, Math. Comp. 87 (2018); the `u/(1+u)` form of
  Higham's standard model, *Accuracy and Stability of Numerical Algorithms*, eq. (2.4)). Its
  **exact equality set** is `n = 0` or `n = (2^(m+1) + 1) * 2^k` (`roundMag_relErr_eq_iff`), and no
  larger constant is valid (`relErr_const_optimal`). The second standard model
  `|RN(x) - x| ≤ u * |RN(x)|` (Higham eq. (2.5)) and the ufp form `|RN(x) - x| ≤ u * ufp(x)`
  (Rump–Ogita–Oishi) hold and are attained on the same family;
* (ii) `roundMag` is **monotone and idempotent**: a monotone retraction onto the representable
  magnitudes;
* (iii) `roundMag` is **a nearest point** of the representable set: `|RN(n) - n| ≤ |r - n|` for
  every `r` with `roundMag r = r`;
* (iv) for the signed rounding `rn` and representable `a`, `b`:
  `|rn (a + b) - (a + b)| ≤ min |a| |b|`, the assumption (1.6) of Lange–Rump's any-order
  summation estimates (BIT 57, 2017) and the input of the error-free transformations.

The error-free transformations (the representable error of an addition, Dekker's Fast2Sum, the
six-rounding TwoSum), the standard model of the kernel adder `FloatFormat.add?`, the bit-exact
summation trees as `RoundedEval` traces with the Lange–Rump bound, and the binary32 corollary are in
`ExactNumerics.IEEE754.BitExactSummation`.

Credit: (i) with its attaining family and (ii) were first proved by another session's F01 swarm
lane in scratch files that are not in the package (`F01-C3`: `roundMag_rel_error`,
`roundMag_tie`; `F01-C8`: `rm_le_of_dvd`, `le_rm_of_dvd`, `rm_mono`, `rm_idem`). `relErr_core`,
`roundMag_le_of_dvd`, `le_roundMag_of_dvd` and `roundMag_mono` are lifted from there; the
attaining family runs through `roundMag_scale` and idempotence through
`roundMag_small_mul_pow`. This module is the single landing of those claims.

SCOPE AND WHAT IS NOT CLAIMED. Values are integers in ticks, so every input lies on the grid of
the format's subnormals (sums and differences of floats); the exponent is unbounded above (no
overflow, infinity or NaN) and the rounding is ties-to-even only. Not claimed: arbitrary real
inputs (they need an extra absolute subnormal term), directed or faithful roundings, overflow
(treated for binary32 only, in `BitExactSummation`, through the finite-range premise of
`Binary32.project_int_eq_round`).

Machine-checked, `0 sorry`, standard axioms only (`propext`, `Classical.choice`, `Quot.sound`); NO DATA / `law` extent.
-/

namespace ExactNumerics.IEEE754.BitExactStandardModel

open VerificationKernel.Kernel
open VerificationKernel.Foundations.Numerics.BitExactStandardModel

section Grid

variable (F : FloatFormat)

/-- Every magnitude below `2^(m+1)` is representable. -/
theorem roundMag_of_lt {n : ℕ} (h : n < 2 ^ (F.mantissaBits + 1)) : F.roundMag n = n := by
  apply roundMag_of_log2_le
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · rw [Nat.log2_zero]; exact Nat.zero_le _
  · have := (Nat.log2_lt hn.ne').2 h
    omega

/-- Every magnitude is below `2^(m+1)` of its own steps. -/
theorem lt_pow_mul_step (n : ℕ) : n < 2 ^ (F.mantissaBits + 1) * F.step n := by
  by_cases h : F.mantissaBits ≤ n.log2
  · calc n < 2 ^ (n.log2 + 1) := Nat.lt_log2_self
      _ = 2 ^ (F.mantissaBits + 1) * F.step n := by
        rw [pow_succ, pow_succ, mul_comm (2 ^ F.mantissaBits) 2, mul_assoc, pow_mul_step F h,
          mul_comm]
  · have h' : n.log2 ≤ F.mantissaBits := by omega
    rw [step_eq_one_of_log2_le F h', mul_one]
    calc n < 2 ^ (n.log2 + 1) := Nat.lt_log2_self
      _ ≤ 2 ^ (F.mantissaBits + 1) := Nat.pow_le_pow_right (by norm_num) (by omega)

theorem log2_mono {x y : ℕ} (h : x ≤ y) : x.log2 ≤ y.log2 := by
  rcases Nat.eq_zero_or_pos x with rfl | hx
  · rw [Nat.log2_zero]; exact Nat.zero_le _
  · exact (Nat.le_log2 (by omega)).2 ((Nat.log2_self_le hx.ne').trans h)

/-- The step is monotone, and a smaller step divides a larger one. -/
theorem step_dvd_step {x y : ℕ} (h : x ≤ y) : F.step x ∣ F.step y := by
  unfold FloatFormat.step FloatFormat.shift
  exact pow_dvd_pow 2 (Nat.sub_le_sub_right (log2_mono h) _)

/-- A magnitude of at most `m + 1` significant bits is representable. -/
theorem roundMag_small_mul_pow {E : ℕ} (hE : E < 2 ^ (F.mantissaBits + 1)) (j : ℕ) :
    F.roundMag (E * 2 ^ j) = E * 2 ^ j := by
  rw [F.roundMag_scale, roundMag_of_lt F hE]

/-- Representable magnitudes are exactly those on their own grid. -/
theorem roundMag_eq_self_iff (n : ℕ) : F.roundMag n = n ↔ F.step n ∣ n :=
  ⟨fun h => by have := F.step_dvd_roundMag n; rwa [h] at this, F.roundMag_exact⟩

end Grid

section RelErr

variable (F : FloatFormat)

/-- `2^m` is even, since every format stores at least one fraction bit. -/
theorem two_pow_mantissa_even : 2 ^ F.mantissaBits % 2 = 0 := by
  obtain ⟨j, hj⟩ : ∃ j, F.mantissaBits = j + 1 := ⟨F.mantissaBits - 1, by have := F.hmant; omega⟩
  rw [hj, pow_succ]
  omega

/-- The tie `2^(m+1) + 1` goes down to the even neighbour `2^(m+1)`. -/
theorem roundMag_tie_base :
    F.roundMag (2 ^ (F.mantissaBits + 1) + 1) = 2 ^ (F.mantissaBits + 1) := by
  have h2 : 2 ^ 1 ≤ 2 ^ (F.mantissaBits + 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
  have hlo : 2 ^ (F.mantissaBits + 1) ≤ 2 ^ (F.mantissaBits + 1) + 1 := Nat.le_add_right _ _
  have hhi : 2 ^ (F.mantissaBits + 1) + 1 < 2 ^ (F.mantissaBits + 1 + 1) := by
    rw [pow_succ 2 (F.mantissaBits + 1)]
    omega
  have hs : F.step (2 ^ (F.mantissaBits + 1) + 1) = 2 := by
    simpa using F.step_of_binade (E := 1) hlo hhi
  have heven := two_pow_mantissa_even F
  have hparts : 2 ^ (F.mantissaBits + 1) + 1 =
      2 ^ F.mantissaBits * F.step (2 ^ (F.mantissaBits + 1) + 1) + 1 := by
    rw [hs, pow_succ]
  have hR := F.roundMag_of_parts hparts (by rw [hs]; norm_num)
  rw [hR, hs, if_neg (by omega), pow_succ]

/-- **(i) is attained** on the whole family `n = (2^(m+1) + 1) * 2^k` (ties to even going down). -/
theorem roundMag_relErr_attained (k : ℕ) :
    (2 ^ (F.mantissaBits + 1) + 1) *
        ((F.roundMag ((2 ^ (F.mantissaBits + 1) + 1) * 2 ^ k) : ℤ) -
          (((2 ^ (F.mantissaBits + 1) + 1) * 2 ^ k : ℕ) : ℤ)).natAbs =
      (2 ^ (F.mantissaBits + 1) + 1) * 2 ^ k := by
  rw [F.roundMag_scale, roundMag_tie_base F]
  have key : ((2 ^ (F.mantissaBits + 1) * 2 ^ k : ℕ) : ℤ) -
      (((2 ^ (F.mantissaBits + 1) + 1) * 2 ^ k : ℕ) : ℤ) = -((2 ^ k : ℕ) : ℤ) := by
    push_cast; ring
  rw [key, Int.natAbs_neg, Int.natAbs_natCast]

/-- **The constant of (i) is optimal**: any `c` with `c * |RN(n) - n| ≤ n` for every `n` is at most
`2^(m+1) + 1`. -/
theorem relErr_const_optimal {c : ℕ}
    (hc : ∀ n : ℕ, c * ((F.roundMag n : ℤ) - n).natAbs ≤ n) :
    c ≤ 2 ^ (F.mantissaBits + 1) + 1 := by
  have h := hc (2 ^ (F.mantissaBits + 1) + 1)
  rw [roundMag_tie_base F] at h
  have key : ∀ A : ℕ, ((A : ℤ) - ((A + 1 : ℕ) : ℤ)).natAbs = 1 := fun A => by omega
  rwa [key, mul_one] at h

end RelErr

section Order

variable (F : FloatFormat)

/-- The rounding never passes a point of its own grid at or above the input (swarm `F01-C8`). -/
theorem roundMag_le_of_dvd {n x : ℕ} (hx : F.step n ∣ x) (hle : n ≤ x) :
    F.roundMag n ≤ x := by
  have hs := F.step_pos n
  have hdm := Nat.div_add_mod' n (F.step n)
  obtain ⟨k, rfl⟩ := hx
  rw [Nat.mul_comm (F.step n) k] at hle ⊢
  unfold FloatFormat.roundMag
  dsimp only
  split_ifs with hc
  · apply Nat.mul_le_mul_right
    by_contra hcon
    have h1 : k * F.step n ≤ n / F.step n * F.step n := Nat.mul_le_mul_right _ (by omega)
    omega
  · omega

/-- The rounding never drops below a point of its own grid at or below the input (swarm
`F01-C8`). -/
theorem le_roundMag_of_dvd {n x : ℕ} (hx : F.step n ∣ x) (hle : x ≤ n) :
    x ≤ F.roundMag n := by
  have hs := F.step_pos n
  obtain ⟨k, rfl⟩ := hx
  rw [Nat.mul_comm (F.step n) k] at hle ⊢
  have hk : k ≤ n / F.step n := (Nat.le_div_iff_mul_le hs).2 hle
  have h2 : k * F.step n ≤ n / F.step n * F.step n := Nat.mul_le_mul_right _ hk
  unfold FloatFormat.roundMag
  dsimp only
  split_ifs
  · rw [add_mul, one_mul]; omega
  · exact h2

/-- **(ii) The rounding is monotone**, in every format (proof lifted from swarm `F01-C8`). -/
theorem roundMag_mono : Monotone F.roundMag := by
  intro n n' hnn
  have hs := F.step_pos n
  rcases Nat.lt_trichotomy (F.shift n) (F.shift n') with hlt | heq | hgt
  · have hL : n.log2 < n'.log2 := by unfold FloatFormat.shift at hlt; omega
    have hn' : n' ≠ 0 := by
      rintro rfl
      rw [Nat.log2_zero] at hL
      omega
    have h1 : n ≤ 2 ^ n'.log2 :=
      (Nat.lt_log2_self.trans_le (Nat.pow_le_pow_right (by norm_num) hL)).le
    have h2 : 2 ^ n'.log2 ≤ n' := Nat.log2_self_le hn'
    have d1 : F.step n ∣ 2 ^ n'.log2 := pow_dvd_pow 2 (by unfold FloatFormat.shift; omega)
    have d2 : F.step n' ∣ 2 ^ n'.log2 := pow_dvd_pow 2 (by unfold FloatFormat.shift; omega)
    exact (roundMag_le_of_dvd F d1 h1).trans (le_roundMag_of_dvd F d2 h2)
  · have hss : F.step n' = F.step n := by unfold FloatFormat.step; rw [heq]
    have hdm := Nat.div_add_mod' n (F.step n)
    have hr := Nat.mod_lt n hs
    have hdm' := Nat.div_add_mod' n' (F.step n)
    have hr' := Nat.mod_lt n' hs
    have hq : n / F.step n ≤ n' / F.step n := Nat.div_le_div_right hnn
    rcases Nat.eq_or_lt_of_le hq with he | hl
    · have hrr : n % F.step n ≤ n' % F.step n := by
        rw [he] at hdm
        omega
      rw [F.roundMag_of_parts (n := n) (q := n / F.step n) (r := n % F.step n) hdm.symm hr,
        F.roundMag_of_parts (n := n') (q := n / F.step n) (r := n' % F.step n)
          (by rw [hss, he]; exact hdm'.symm) (by rw [hss]; exact hr'), hss]
      apply Nat.mul_le_mul_right
      split_ifs <;> omega
    · have hx1 : n ≤ n' / F.step n * F.step n := by
        have h3 : (n / F.step n + 1) * F.step n ≤ n' / F.step n * F.step n :=
          Nat.mul_le_mul_right _ hl
        rw [add_mul, one_mul] at h3
        omega
      have hx2 : n' / F.step n * F.step n ≤ n' := Nat.div_mul_le_self _ _
      exact (roundMag_le_of_dvd F (dvd_mul_left _ _) hx1).trans
        (le_roundMag_of_dvd F (by rw [hss]; exact dvd_mul_left _ _) hx2)
  · exfalso
    have hL : n'.log2 < n.log2 := by unfold FloatFormat.shift at hgt; omega
    have hn : n ≠ 0 := by
      rintro rfl
      rw [Nat.log2_zero] at hL
      omega
    have h1 : n' < 2 ^ n.log2 :=
      Nat.lt_log2_self.trans_le (Nat.pow_le_pow_right (by norm_num) hL)
    have h2 := Nat.log2_self_le hn
    omega

/-- **(ii) The rounding is idempotent**: a rounded magnitude has at most `m + 1` significant bits,
the carry into the next binade included. -/
theorem roundMag_idem (n : ℕ) : F.roundMag (F.roundMag n) = F.roundMag n := by
  have hp := F.step_pos n
  have hdm := Nat.div_add_mod' n (F.step n)
  have hr := Nat.mod_lt n hp
  have hq : n / F.step n < 2 ^ (F.mantissaBits + 1) :=
    (Nat.div_lt_iff_lt_mul hp).2 (lt_pow_mul_step F n)
  have hR := F.roundMag_of_parts (n := n) (q := n / F.step n) (r := n % F.step n) hdm.symm hr
  obtain ⟨Q, hQ, hQle⟩ : ∃ Q, F.roundMag n = Q * F.step n ∧ Q ≤ 2 ^ (F.mantissaBits + 1) := by
    rw [hR]
    split_ifs
    · exact ⟨_, rfl, hq⟩
    · exact ⟨_, rfl, hq.le⟩
  rw [hQ]
  unfold FloatFormat.step
  rcases Nat.lt_or_ge Q (2 ^ (F.mantissaBits + 1)) with hlt | hge
  · exact roundMag_small_mul_pow F hlt _
  · have hQe : Q = 2 ^ (F.mantissaBits + 1) := le_antisymm hQle hge
    have e : Q * 2 ^ F.shift n = 1 * 2 ^ (F.mantissaBits + 1 + F.shift n) := by
      rw [hQe, one_mul, ← pow_add]
    rw [e]
    exact roundMag_small_mul_pow F (Nat.one_lt_two_pow (by omega)) _

end Order

section Nearest

variable (F : FloatFormat)

/-- No representable magnitude lies strictly inside the rounding cell `(q s, (q + 1) s)` of `n`. -/
theorem rep_outside_cell {n r : ℕ} (hr : F.roundMag r = r) :
    r ≤ n / F.step n * F.step n ∨ n / F.step n * F.step n + F.step n ≤ r := by
  by_contra hcon
  rw [not_or, not_le, not_le] at hcon
  obtain ⟨h1, h2⟩ := hcon
  have hp := F.step_pos n
  by_cases hbig : 2 ^ F.mantissaBits ≤ n
  · have hn : n ≠ 0 := (lt_of_lt_of_le (by positivity) hbig).ne'
    have hL : F.mantissaBits ≤ n.log2 := (Nat.le_log2 hn).2 hbig
    obtain ⟨E, hE⟩ : ∃ E, n.log2 = F.mantissaBits + E := ⟨n.log2 - F.mantissaBits, by omega⟩
    have hlo : 2 ^ (F.mantissaBits + E) ≤ n := by rw [← hE]; exact Nat.log2_self_le hn
    have hhi : n < 2 ^ (F.mantissaBits + E + 1) := by rw [← hE]; exact Nat.lt_log2_self
    have hs := F.step_of_binade hlo hhi
    have hq1 : 2 ^ F.mantissaBits ≤ n / F.step n := by
      rw [Nat.le_div_iff_mul_le hp, hs, ← pow_add]; exact hlo
    have hq2 : n / F.step n < 2 ^ (F.mantissaBits + 1) :=
      (Nat.div_lt_iff_lt_mul hp).2 (lt_pow_mul_step F n)
    have hm1 : 2 ^ F.mantissaBits * F.step n ≤ n / F.step n * F.step n :=
      Nat.mul_le_mul_right _ hq1
    have hm2 : (n / F.step n + 1) * F.step n ≤ 2 ^ (F.mantissaBits + 1) * F.step n :=
      Nat.mul_le_mul_right _ hq2
    rw [add_mul, one_mul] at hm2
    have e1 : 2 ^ F.mantissaBits * F.step n = 2 ^ (F.mantissaBits + E) := by rw [hs, ← pow_add]
    have e2 : 2 ^ (F.mantissaBits + 1) * F.step n = 2 ^ (F.mantissaBits + E + 1) := by
      rw [hs, ← pow_add, show F.mantissaBits + 1 + E = F.mantissaBits + E + 1 by omega]
    have hsr := F.step_of_binade (n := r) (E := E) (by omega) (by omega)
    have hd : F.step r ∣ r := (roundMag_eq_self_iff F r).1 hr
    rw [hsr, ← hs] at hd
    obtain ⟨j, hj⟩ := hd
    rw [hj] at h1 h2
    have hj1 : n / F.step n < j := by
      by_contra hc
      have := Nat.mul_le_mul_left (F.step n) (not_lt.mp hc)
      rw [mul_comm (F.step n) (n / F.step n)] at this
      omega
    have hj2 : j < n / F.step n + 1 := by
      by_contra hc
      have := Nat.mul_le_mul_left (F.step n) (not_lt.mp hc)
      rw [mul_add, mul_one, mul_comm (F.step n) (n / F.step n)] at this
      omega
    omega
  · have hs : F.step n = 1 := by
      apply step_eq_one_of_log2_le
      rcases Nat.eq_zero_or_pos n with h0 | hpos
      · rw [h0, Nat.log2_zero]; exact Nat.zero_le _
      · have := (Nat.log2_lt hpos.ne').2 (not_le.mp hbig)
        omega
    rw [hs] at h1 h2
    simp only [Nat.div_one, Nat.mul_one] at h1 h2
    omega

/-- **(iii) Nearest property.** `RN(n)` is at least as close to `n` as every representable `r`
(`roundMag r = r`). -/
theorem roundMag_nearest {n r : ℕ} (hr : F.roundMag r = r) :
    ((F.roundMag n : ℤ) - n).natAbs ≤ ((r : ℤ) - n).natAbs := by
  have hp := F.step_pos n
  have hdm := Nat.div_add_mod' n (F.step n)
  have hrm := Nat.mod_lt n hp
  have hR := F.roundMag_of_parts (n := n) (q := n / F.step n) (r := n % F.step n) hdm.symm hrm
  have hcell := rep_outside_cell F (n := n) hr
  rw [hR]
  clear hR
  split_ifs with hc
  · rw [add_mul, one_mul]
    generalize n / F.step n * F.step n = A at *
    generalize n % F.step n = ρ at *
    generalize F.step n = s at *
    omega
  · generalize n / F.step n * F.step n = A at *
    generalize n % F.step n = ρ at *
    generalize F.step n = s at *
    omega

/-- **The second standard model** (Higham eq. (2.5)): `2^(m+1) * |RN(n) - n| ≤ RN(n)`, that is
`|RN(n) - n| ≤ u * RN(n)`. -/
theorem roundMag_relErr_result (n : ℕ) :
    2 ^ (F.mantissaBits + 1) * ((F.roundMag n : ℤ) - n).natAbs ≤ F.roundMag n := by
  by_cases hm : n.log2 ≤ F.mantissaBits
  · rw [roundMag_of_log2_le F hm]; simp
  · have hm' : F.mantissaBits ≤ n.log2 := by omega
    have hn : n ≠ 0 := by
      rintro rfl
      rw [Nat.log2_zero] at hm
      exact hm (Nat.zero_le _)
    have hpow := pow_mul_step F hm'
    have hdvd : F.step n ∣ 2 ^ n.log2 := ⟨2 ^ F.mantissaBits, by rw [← hpow, mul_comm]⟩
    have hlow : 2 ^ n.log2 ≤ F.roundMag n := le_roundMag_of_dvd F hdvd (Nat.log2_self_le hn)
    have hnear := F.roundMag_near n
    have he2 : 2 * ((F.roundMag n : ℤ) - n).natAbs ≤ F.step n := by omega
    calc 2 ^ (F.mantissaBits + 1) * ((F.roundMag n : ℤ) - n).natAbs
        = 2 ^ F.mantissaBits * (2 * ((F.roundMag n : ℤ) - n).natAbs) := by ring
      _ ≤ 2 ^ F.mantissaBits * F.step n := Nat.mul_le_mul_left _ he2
      _ = 2 ^ n.log2 := hpow
      _ ≤ F.roundMag n := hlow

/-- The second standard model is attained on the same tie family. -/
theorem roundMag_relErr_result_attained (k : ℕ) :
    2 ^ (F.mantissaBits + 1) *
        ((F.roundMag ((2 ^ (F.mantissaBits + 1) + 1) * 2 ^ k) : ℤ) -
          (((2 ^ (F.mantissaBits + 1) + 1) * 2 ^ k : ℕ) : ℤ)).natAbs =
      F.roundMag ((2 ^ (F.mantissaBits + 1) + 1) * 2 ^ k) := by
  rw [F.roundMag_scale, roundMag_tie_base F]
  have key : ((2 ^ (F.mantissaBits + 1) * 2 ^ k : ℕ) : ℤ) -
      (((2 ^ (F.mantissaBits + 1) + 1) * 2 ^ k : ℕ) : ℤ) = -((2 ^ k : ℕ) : ℤ) := by
    push_cast; ring
  rw [key, Int.natAbs_neg, Int.natAbs_natCast]

/-- **The ufp form of the error bound** (the unit-in-the-first-place calculus of Rump–Ogita–Oishi,
*Accurate floating-point summation, part I*, SIAM J. Sci. Comput. 31, 2008):
`2^(m+1) * |RN(n) - n| ≤ 2^(log2 n)`, that is `|RN(n) - n| ≤ u * ufp(n)`. It is incomparable with
(i): sharper near the top of a binade, weaker just above a power of two. -/
theorem roundMag_err_ufp (n : ℕ) :
    2 ^ (F.mantissaBits + 1) * ((F.roundMag n : ℤ) - n).natAbs ≤ 2 ^ n.log2 := by
  by_cases hm : n.log2 ≤ F.mantissaBits
  · rw [roundMag_of_log2_le F hm]; simp
  · have hpow := pow_mul_step F (by omega : F.mantissaBits ≤ n.log2)
    have hnear := F.roundMag_near n
    have he2 : 2 * ((F.roundMag n : ℤ) - n).natAbs ≤ F.step n := by omega
    calc 2 ^ (F.mantissaBits + 1) * ((F.roundMag n : ℤ) - n).natAbs
        = 2 ^ F.mantissaBits * (2 * ((F.roundMag n : ℤ) - n).natAbs) := by ring
      _ ≤ 2 ^ F.mantissaBits * F.step n := Nat.mul_le_mul_left _ he2
      _ = 2 ^ n.log2 := hpow

/-- The ufp form is attained on the same tie family `n = (2^(m+1) + 1) * 2^k`. -/
theorem roundMag_err_ufp_attained (k : ℕ) :
    2 ^ (F.mantissaBits + 1) *
        ((F.roundMag ((2 ^ (F.mantissaBits + 1) + 1) * 2 ^ k) : ℤ) -
          (((2 ^ (F.mantissaBits + 1) + 1) * 2 ^ k : ℕ) : ℤ)).natAbs =
      2 ^ ((2 ^ (F.mantissaBits + 1) + 1) * 2 ^ k).log2 := by
  have hne : 2 ^ (F.mantissaBits + 1) + 1 ≠ 0 := by positivity
  have hl : (2 ^ (F.mantissaBits + 1) + 1).log2 = F.mantissaBits + 1 := by
    apply le_antisymm
    · have h1 : 1 < 2 ^ (F.mantissaBits + 1) := Nat.one_lt_two_pow (by omega)
      have h2 : 2 ^ (F.mantissaBits + 1) + 1 < 2 ^ (F.mantissaBits + 1 + 1) := by
        rw [pow_succ 2 (F.mantissaBits + 1)]
        omega
      have := (Nat.log2_lt hne).2 h2
      omega
    · exact (Nat.le_log2 hne).2 (Nat.le_add_right _ _)
  rw [FloatFormat.log2_mul_two_pow (n := 2 ^ (F.mantissaBits + 1) + 1) hne k, hl,
    F.roundMag_scale, roundMag_tie_base F]
  have key : ((2 ^ (F.mantissaBits + 1) * 2 ^ k : ℕ) : ℤ) -
      (((2 ^ (F.mantissaBits + 1) + 1) * 2 ^ k : ℕ) : ℤ) = -((2 ^ k : ℕ) : ℤ) := by
    push_cast; ring
  rw [key, Int.natAbs_neg, Int.natAbs_natCast, ← pow_add]

/-- Equality in the arithmetic core forces a down-going tie at quotient `P`. -/
theorem relErr_core_eq {P s q r n R : ℕ} (hn : n = q * s + r) (hr : r < s) (hq : P ≤ q)
    (hP : 0 < P) (hPeven : P % 2 = 0)
    (hR : R = (if s < 2 * r ∨ (s = 2 * r ∧ q % 2 = 1) then q + 1 else q) * s)
    (heq : (2 * P + 1) * ((R : ℤ) - (n : ℤ)).natAbs = n) :
    s = 2 * r ∧ n = (2 * P + 1) * r := by
  have hs : 0 < s := by omega
  have hPq : P * s ≤ q * s := Nat.mul_le_mul_right s hq
  split_ifs at hR with hc
  · exfalso
    have hR' : R = q * s + s := by rw [hR]; ring
    have he : ((R : ℤ) - (n : ℤ)).natAbs = s - r := by
      rw [hR', hn]
      generalize q * s = A
      omega
    rw [he] at heq
    have h1 : 2 * (s - r) ≤ s := by omega
    have h2 : P * (2 * (s - r)) ≤ P * s := Nat.mul_le_mul_left P h1
    have h3 : (2 * P + 1) * (s - r) = P * (2 * (s - r)) + (s - r) := by ring
    have h4 : P * (2 * (s - r)) = P * s := by omega
    have h5 : P * s = q * s := by omega
    have h6 : 2 * (s - r) = s := Nat.eq_of_mul_eq_mul_left hP h4
    have h7 : P = q := Nat.eq_of_mul_eq_mul_right hs h5
    omega
  · have he : ((R : ℤ) - (n : ℤ)).natAbs = r := by
      rw [hR, hn]
      generalize q * s = A
      omega
    rw [he] at heq
    have h1 : 2 * r ≤ s := by omega
    have h2 : P * (2 * r) ≤ P * s := Nat.mul_le_mul_left P h1
    have h3 : (2 * P + 1) * r = P * (2 * r) + r := by ring
    have h4 : P * (2 * r) = P * s := by omega
    have h6 : 2 * r = s := Nat.eq_of_mul_eq_mul_left hP h4
    exact ⟨h6.symm, heq.symm⟩

/-- **The exact equality set of (i).** `(2^(m+1) + 1) * |RN(n) - n| = n` holds exactly when `n = 0`
or `n = (2^(m+1) + 1) * 2^k`: the Jeannerod–Rump bound is attained only at these ties. -/
theorem roundMag_relErr_eq_iff (n : ℕ) :
    (2 ^ (F.mantissaBits + 1) + 1) * ((F.roundMag n : ℤ) - n).natAbs = n ↔
      n = 0 ∨ ∃ k : ℕ, n = (2 ^ (F.mantissaBits + 1) + 1) * 2 ^ k := by
  constructor
  · intro heq
    by_cases hm : n.log2 ≤ F.mantissaBits
    · left
      rw [roundMag_of_log2_le F hm] at heq
      simpa using heq.symm
    · right
      have hm' : F.mantissaBits ≤ n.log2 := by omega
      have hn : n ≠ 0 := by
        rintro rfl
        rw [Nat.log2_zero] at hm
        exact hm (Nat.zero_le _)
      have hsp := F.step_pos n
      have hdm := Nat.div_add_mod' n (F.step n)
      have hr := Nat.mod_lt n hsp
      have hq : 2 ^ F.mantissaBits ≤ n / F.step n := by
        rw [Nat.le_div_iff_mul_le hsp, pow_mul_step F hm']
        exact Nat.log2_self_le hn
      have hR := F.roundMag_of_parts (n := n) (q := n / F.step n) (r := n % F.step n)
        hdm.symm hr
      have hs2 : F.step n = 2 * 2 ^ (n.log2 - F.mantissaBits - 1) := by
        unfold FloatFormat.step FloatFormat.shift
        rw [← pow_succ']
        congr 1
        omega
      have heq' := heq
      rw [pow_succ, mul_comm (2 ^ F.mantissaBits) 2] at heq'
      obtain ⟨h1, h2⟩ := relErr_core_eq hdm.symm hr hq (by positivity)
        (two_pow_mantissa_even F) hR heq'
      refine ⟨n.log2 - F.mantissaBits - 1, ?_⟩
      have hr' : n % F.step n = 2 ^ (n.log2 - F.mantissaBits - 1) := by omega
      calc n = (2 * 2 ^ F.mantissaBits + 1) * (n % F.step n) := h2
        _ = (2 ^ (F.mantissaBits + 1) + 1) * 2 ^ (n.log2 - F.mantissaBits - 1) := by
          rw [hr', pow_succ, mul_comm (2 ^ F.mantissaBits) 2]
  · rintro (rfl | ⟨k, rfl⟩)
    · simp [FloatFormat.roundMag_zero]
    · exact roundMag_relErr_attained F k

end Nearest

section Signed

variable (F : FloatFormat)

/-- Representable tick values: those fixed by the rounding. -/
def Representable (z : ℤ) : Prop := F.roundMag z.natAbs = z.natAbs

instance (z : ℤ) : Decidable (Representable F z) := inferInstanceAs (Decidable (_ = _))

@[simp] theorem natAbs_rn (z : ℤ) : (rn F z).natAbs = F.roundMag z.natAbs :=
  Binary32.natAbs_signedMagnitude _ _

theorem rep_iff (z : ℤ) : Representable F z ↔ F.step z.natAbs ∣ z.natAbs := roundMag_eq_self_iff F _

theorem rep_zero : Representable F 0 := by simp [Representable, FloatFormat.roundMag_zero]

theorem rep_neg_iff (z : ℤ) : Representable F (-z) ↔ Representable F z := by simp [Representable]

/-- The rounding fixes every representable value. -/
theorem rn_of_rep {z : ℤ} (hz : Representable F z) : rn F z = z := by
  rcases lt_or_ge z 0 with h | h
  · rw [rn_of_neg F h, hz]; omega
  · rw [rn_of_nonneg F h, hz]; omega

/-- Every rounded value is representable. -/
theorem rep_rn (z : ℤ) : Representable F (rn F z) := by
  unfold Representable
  rw [natAbs_rn, roundMag_idem]

theorem rn_idem (z : ℤ) : rn F (rn F z) = rn F z := rn_of_rep F (rep_rn F z)

/-- The signed rounding is odd. -/
theorem rn_neg (z : ℤ) : rn F (-z) = -rn F z := by
  rcases lt_trichotomy z 0 with h | rfl | h
  · rw [rn_of_nonneg F (by omega), rn_of_neg F h, Int.natAbs_neg, neg_neg]
  · simp [rn, Binary32.signedMagnitude, FloatFormat.roundMag_zero]
  · rw [rn_of_neg F (by omega), rn_of_nonneg F h.le, Int.natAbs_neg]

/-- The signed rounding is monotone. -/
theorem rn_mono : Monotone (rn F) := by
  intro x y hxy
  rcases lt_or_ge x 0 with hx | hx <;> rcases lt_or_ge y 0 with hy | hy
  · rw [rn_of_neg F hx, rn_of_neg F hy]
    have := roundMag_mono F (show y.natAbs ≤ x.natAbs by omega)
    omega
  · rw [rn_of_neg F hx, rn_of_nonneg F hy]; omega
  · omega
  · rw [rn_of_nonneg F hx, rn_of_nonneg F hy]
    have := roundMag_mono F (show x.natAbs ≤ y.natAbs by omega)
    omega

/-- The second standard model, signed: `2^(m+1) * |rn z - z| ≤ |rn z|`. -/
theorem rn_relErr_result (z : ℤ) :
    (2 ^ (F.mantissaBits + 1) : ℤ) * |rn F z - z| ≤ |rn F z| := by
  have h := roundMag_relErr_result F z.natAbs
  rw [← natAbs_rn_sub F z, ← natAbs_rn F z] at h
  rw [Int.abs_eq_natAbs, Int.abs_eq_natAbs]
  exact_mod_cast h

/-- **(iii), signed.** `rn z` is a nearest representable value to `z`. -/
theorem rn_nearest {r : ℤ} (hr : Representable F r) (z : ℤ) : |rn F z - z| ≤ |r - z| := by
  have h := roundMag_nearest F (n := z.natAbs) hr
  have h2 : (((r.natAbs : ℕ) : ℤ) - (z.natAbs : ℤ)).natAbs ≤ (r - z).natAbs := by omega
  rw [Int.abs_eq_natAbs, Int.abs_eq_natAbs, natAbs_rn_sub]
  exact_mod_cast h.trans h2

/-- **(iv) The min property.** For representable `a`, `b` the rounding error of `a + b` is at most
`min |a| |b|`. -/
theorem rn_add_min {a b : ℤ} (ha : Representable F a) (hb : Representable F b) :
    |rn F (a + b) - (a + b)| ≤ min |a| |b| := by
  refine le_min ?_ ?_
  · calc |rn F (a + b) - (a + b)| ≤ |b - (a + b)| := rn_nearest F hb (a + b)
      _ = |a| := by rw [show b - (a + b) = -a by ring, abs_neg]
  · calc |rn F (a + b) - (a + b)| ≤ |a - (a + b)| := rn_nearest F ha (a + b)
      _ = |b| := by rw [show a - (a + b) = -b by ring, abs_neg]

end Signed

section Witnesses

open FloatFormat

/-- Planted cases of (i) at fp4 E2M1 (`m = 1`): `5` ties down to `4` with equality `5 * 1 = 5`,
and the constant `2^(m+1) + 2` already fails there. -/
theorem fp4_relErr_planted :
    fp4_e2m1.roundMag 5 = 4 ∧
      (2 ^ (fp4_e2m1.mantissaBits + 1) + 1) * ((fp4_e2m1.roundMag 5 : ℤ) - 5).natAbs = 5 ∧
      ¬ (2 ^ (fp4_e2m1.mantissaBits + 1) + 2) * ((fp4_e2m1.roundMag 5 : ℤ) - 5).natAbs ≤ 5 := by
  decide

/-- Off the tie family the equality is not owed: `7` (a tie with odd quotient) rounds up to `8`. -/
theorem fp4_relErr_off_family :
    fp4_e2m1.roundMag 7 = 8 ∧
      (2 ^ (fp4_e2m1.mantissaBits + 1) + 1) * ((fp4_e2m1.roundMag 7 : ℤ) - 7).natAbs ≠ 7 := by
  decide

/-- The tie `2^(m+1) + 1` in each of the four instance formats. -/
theorem four_formats_tie :
    binary32.roundMag (2 ^ 24 + 1) = 2 ^ 24 ∧ bfloat16.roundMag (2 ^ 8 + 1) = 2 ^ 8 ∧
      fp8_e4m3.roundMag (2 ^ 4 + 1) = 2 ^ 4 ∧ fp4_e2m1.roundMag (2 ^ 2 + 1) = 2 ^ 2 := by
  decide

/-- (ii) across a binade edge: `7 ↦ 8 ↦ 8`; the shortcut `step (RN n) = step n` is false there. -/
theorem fp4_idem_planted :
    fp4_e2m1.roundMag 7 = 8 ∧ fp4_e2m1.roundMag (fp4_e2m1.roundMag 7) = fp4_e2m1.roundMag 7 ∧
      fp4_e2m1.step (fp4_e2m1.roundMag 7) ≠ fp4_e2m1.step 7 := by
  decide

/-- (iii) non-vacuous and needing its premise: `r = 6` is representable and ties with `RN(7) = 8`;
`r = 7` is not representable and would beat it. -/
theorem fp4_nearest_planted :
    fp4_e2m1.roundMag 6 = 6 ∧
      ((fp4_e2m1.roundMag 7 : ℤ) - 7).natAbs = ((6 : ℤ) - 7).natAbs ∧
      fp4_e2m1.roundMag 7 ≠ 7 ∧
      ¬ ((fp4_e2m1.roundMag 7 : ℤ) - 7).natAbs ≤ ((7 : ℤ) - 7).natAbs := by
  decide

/-- (iv) non-vacuous and attained: `6 + (-1) = 5 ↦ 4`, error `1 = min 6 1`. -/
theorem fp4_add_min_witness :
    Representable fp4_e2m1 6 ∧ Representable fp4_e2m1 (-1) ∧
      |rn fp4_e2m1 (6 + -1) - (6 + -1)| = min |(6 : ℤ)| |(-1 : ℤ)| := by
  refine ⟨by decide, by decide, ?_⟩
  rw [show rn fp4_e2m1 (6 + -1) = 4 by decide]
  norm_num

/-- (iv) needs representable operands: `5` is not representable and `0 + 5 ↦ 4` errs by `1 > 0`. -/
theorem fp4_add_min_needs_rep :
    ¬ Representable fp4_e2m1 5 ∧ ¬ |rn fp4_e2m1 (0 + 5) - (0 + 5)| ≤ min |(0 : ℤ)| |(5 : ℤ)| := by
  refine ⟨by decide, ?_⟩
  rw [show rn fp4_e2m1 (0 + 5) = 4 by decide]
  norm_num

end Witnesses

end ExactNumerics.IEEE754.BitExactStandardModel
