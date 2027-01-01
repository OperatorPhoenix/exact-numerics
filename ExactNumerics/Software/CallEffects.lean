import VerificationKernel.Kernel.Source.Demand
import Mathlib.Data.Fintype.Card

/-! L17: finite source facts and transitive effects. The source translator must
still prove its one-step simulation and bind all actual targets/aliases.
This is not an inference of those premises from a graph fixed point. -/

namespace ExactNumerics.Software.CallEffects

variable {F C : Type*}

structure Model (F C : Type*) where
  direct : F → Set C
  calls : F → Set F

def step (m : Model F C) (x : F → Set C) : F → Set C :=
  fun f => m.direct f ∪ {c | ∃ g, g ∈ m.calls f ∧ c ∈ x g}

theorem step_mono (m : Model F C) : Monotone (step m) := by
  intro x y h f c hc
  rcases hc with hd | ⟨g,hg,hc⟩
  · exact Or.inl hd
  · exact Or.inr ⟨g,hg,h g hc⟩

noncomputable def operator (m : Model F C) : (F → Set C) →o (F → Set C) :=
  ⟨step m, step_mono m⟩

noncomputable def closure (m : Model F C) : F → Set C := (operator m).lfp

theorem closure_fixed (m : Model F C) : step m (closure m) = closure m :=
  (operator m).map_lfp

theorem direct_in (m : Model F C) (f : F) : m.direct f ⊆ closure m f := by
  intro c hc
  have h := congrFun (closure_fixed m) f
  rw [← h]
  exact Or.inl hc

theorem call_in (m : Model F C) {f g : F} (hg : g ∈ m.calls f) :
    closure m g ⊆ closure m f := by
  intro c hc
  have h := congrFun (closure_fixed m) f
  rw [← h]
  exact Or.inr ⟨g,hg,hc⟩

theorem closure_le (m : Model F C) (x : F → Set C)
    (direct : ∀ f, m.direct f ⊆ x f)
    (calls : ∀ f g, g ∈ m.calls f → x g ⊆ x f) : closure m ≤ x := by
  apply (operator m).lfp_le
  intro f c hc
  rcases hc with hd | ⟨g,hg,hc⟩
  · exact direct f hd
  · exact calls f g hg hc

/-- A finite source call path ending at a direct effect. No termination
assumption about every possible invocation is introduced. -/
inductive Via (m : Model F C) : F → C → Prop
  | direct {f c} (h : c ∈ m.direct f) : Via m f c
  | call {f g c} (h : g ∈ m.calls f) (sub : Via m g c) : Via m f c

theorem via_in (m : Model F C) {f : F} {c : C} (h : Via m f c) : c ∈ closure m f := by
  induction h with
  | direct hd => exact direct_in m _ hd
  | call hg _ ih => exact call_in m hg ih

theorem closure_iff_via (m : Model F C) (f : F) (c : C) :
    c ∈ closure m f ↔ Via m f c := by
  constructor
  · intro hc
    exact closure_le m (fun f => {c | Via m f c})
      (fun _ _ h => Via.direct h) (fun _ _ h _ hc => Via.call h hc) f hc
  · exact via_in m

/-- An unresolved source target is not discharged by this theorem: both
local effects and every actual callee need explicit source binding. -/
theorem bind_concrete {F' C' : Type*} (actual : Model F' C') (abstract : Model F C)
    (fn : F' → F) (cell : C' → C)
    (local_binding : ∀ f c, c ∈ actual.direct f → cell c ∈ abstract.direct (fn f))
    (call_binding : ∀ f g, g ∈ actual.calls f → fn g ∈ abstract.calls (fn f))
    {f : F'} {c : C'} (h : Via actual f c) : cell c ∈ closure abstract (fn f) := by
  induction h with
  | direct hd => exact direct_in abstract _ (local_binding _ _ hd)
  | call hg _ ih => exact call_in abstract (call_binding _ _ hg) ih

/-- Source simulation supplies the facts used to establish the bindings above.
The final closed abstract state contains every finite reachable source state. -/
theorem reachable_covered {S A : Type*} (next : S → S → Prop) (rep : S → A → Prop)
    (transfer : A → A) (closed : A) (fixed : transfer closed = closed)
    (sound_step : ∀ s t a, next s t → rep s a → rep t (transfer a))
    {s t : S} (initial : rep s closed) (path : Relation.ReflTransGen next s t) :
    rep t closed := by
  induction path with
  | refl => exact initial
  | tail _ hstep ih => simpa [fixed] using sound_step _ _ closed hstep ih

def facts {A : Type*} (advance : Finset A → Finset A) : ℕ → Finset A
  | 0 => ∅
  | n+1 => advance (facts advance n)

theorem facts_step_subset {A : Type*} (advance : Finset A → Finset A)
    (extensive : ∀ x, x ⊆ advance x) (n : ℕ) :
    facts advance n ⊆ facts advance (n+1) := extensive _

theorem facts_card_lower {A : Type*} (advance : Finset A → Finset A)
    (extensive : ∀ x, x ⊆ advance x) (n : ℕ)
    (strict : ∀ k < n, facts advance k ≠ facts advance (k+1)) :
    n ≤ (facts advance n).card := by
  induction n with
  | zero => simp
  | succ n ih =>
      have hn := ih (fun k hk => strict k (by omega))
      have hs : facts advance n ⊂ facts advance (n+1) :=
        (facts_step_subset advance extensive n).ssubset_of_ne (strict n (by omega))
      have hc := Finset.card_lt_card hs
      omega

theorem finite_stabilization {A : Type*} [Fintype A]
    (advance : Finset A → Finset A) (extensive : ∀ x, x ⊆ advance x) :
    ∃ n ≤ Fintype.card A, facts advance n = facts advance (n+1) := by
  by_contra h
  push Not at h
  have lower := facts_card_lower advance extensive (Fintype.card A+1)
    (fun k hk => h k (by omega))
  have upper := Finset.card_le_univ (facts advance (Fintype.card A+1))
  omega

theorem facts_le_closed {A : Type*} (advance : Finset A → Finset A)
    (mono : Monotone advance) (closed : Finset A) (fixed : advance closed = closed)
    (n : ℕ) : facts advance n ⊆ closed := by
  induction n with
  | zero => exact Finset.empty_subset _
  | succ n ih => simpa [facts, fixed] using mono ih

/-- A postfixed result may contain unsupported extra facts. Exact replay from
the seeds is needed for the least result; sound upper coverage is distinct. -/
theorem least_stable_facts {A : Type*} (advance : Finset A → Finset A)
    (mono : Monotone advance) (n : ℕ)
    (stopped : facts advance n = facts advance (n+1)) :
    advance (facts advance n) = facts advance n ∧
      ∀ x, advance x = x → facts advance n ⊆ x := by
  exact ⟨stopped.symm, fun x hx => facts_le_closed advance mono x hx n⟩

end ExactNumerics.Software.CallEffects
