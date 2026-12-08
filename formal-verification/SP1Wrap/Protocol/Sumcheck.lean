import Mathlib.Algebra.MvPolynomial.Equiv
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Tactic

/-!
Soundness and completeness of the sumcheck verifier `partially_verify_sumcheck_proof`
(`slop/crates/sumcheck/src/verifier.rs`) as an interactive protocol, and the zerocheck reduction.
-/

namespace SP1Wrap.Sumcheck

open Finset MvPolynomial
open scoped Polynomial

noncomputable section

variable {F : Type*} [Field F] {n d : ℕ}

/-- The verifier's final claim. `P` maps the challenges sent so far to the round polynomial. -/
def verify [DecidableEq F] (d : ℕ) (P : List F → F[X]) (c : F) : {n : ℕ} → (Fin n → F) → Option F
  | 0, _ => some c
  | _ + 1, r =>
    if (P []).natDegree ≤ d ∧ (P []).eval 0 + (P []).eval 1 = c then
      verify d (fun l => P (r 0 :: l)) ((P []).eval (r 0)) (Fin.tail r)
    else none

def hypercubeSum (g : MvPolynomial (Fin n) F) : F :=
  ∑ x : Fin n → Bool, eval (fun i => if x i then 1 else 0) g

/-- `g` with its first variable set to `a`. -/
def fixFirst (a : F) (g : MvPolynomial (Fin (n + 1)) F) : MvPolynomial (Fin n) F :=
  (finSuccEquiv F n g).eval (C a)

/-- `g` summed over the boolean values of every variable but the first. -/
def sumRest (g : MvPolynomial (Fin (n + 1)) F) : F[X] :=
  ∑ x : Fin n → Bool, (finSuccEquiv F n g).map (eval fun i => if x i then 1 else 0)

/-- The honest prover: fix the earlier variables to the challenges, sum over the later ones. -/
def honest : {n : ℕ} → MvPolynomial (Fin n) F → List F → F[X]
  | 0, _, _ => 0
  | _ + 1, g, [] => sumRest g
  | _ + 1, g, a :: l => honest (fixFirst a g) l

private theorem sum_tuple_succ {α M : Type*} [Fintype α] [AddCommMonoid M]
    (f : (Fin (n + 1) → α) → M) : ∑ x, f x = ∑ a, ∑ x : Fin n → α, f (Fin.cons a x) :=
  ((Fin.consEquiv fun _ => α).sum_comp f).symm.trans (Fintype.sum_prod_type _)

private theorem card_tuple_succ_le {α : Type*} [Fintype α] [DecidableEq α]
    {p : (Fin (n + 1) → α) → Prop} [DecidablePred p] {B : Finset α} {k : ℕ} (hB : #B ≤ k)
    (h : ∀ a ∉ B, #{r : Fin n → α | p (Fin.cons a r)} ≤ n * k * Fintype.card α ^ (n - 1)) :
    #{r | p r} ≤ (n + 1) * k * Fintype.card α ^ n := by
  have hq : Fintype.card α * (n * k * Fintype.card α ^ (n - 1)) = n * k * Fintype.card α ^ n := by
    cases n with
    | zero => simp
    | succ n => rw [Nat.add_sub_cancel, pow_succ]; ring
  calc #{r | p r} = ∑ a, #{r : Fin n → α | p (Fin.cons a r)} := by
        simp only [card_filter, sum_tuple_succ]
    _ ≤ ∑ a, ((if a ∈ B then Fintype.card α ^ n else 0) + n * k * Fintype.card α ^ (n - 1)) :=
        sum_le_sum fun a _ => by
          by_cases ha : a ∈ B
          · simpa [ha] using (card_le_univ _).trans (le_add_right (by simp))
          · simpa [ha] using h a ha
    _ = #B * Fintype.card α ^ n + n * k * Fintype.card α ^ n := by simp [sum_add_distrib, hq]
    _ ≤ k * Fintype.card α ^ n + n * k * Fintype.card α ^ n := by gcongr
    _ = (n + 1) * k * Fintype.card α ^ n := by ring

private theorem hypercubeSum_zero (g : MvPolynomial (Fin 0) F) (r : Fin 0 → F) :
    hypercubeSum g = eval r g := by
  rw [eq_C_of_isEmpty g]
  simp [hypercubeSum]

private theorem eval_fixFirst (a : F) (g : MvPolynomial (Fin (n + 1)) F) (r : Fin n → F) :
    eval r (fixFirst a g) = eval (Fin.cons a r) g := by
  rw [eval_eq_eval_mv_eval', Polynomial.eval_map, fixFirst, ← Polynomial.eval₂_hom, eval_C]

private theorem degreeOf_fixFirst_le {g : MvPolynomial (Fin (n + 1)) F} (hg : ∀ i, g.degreeOf i ≤ d)
    (a : F) (j : Fin n) : (fixFirst a g).degreeOf j ≤ d := by
  rw [fixFirst, Polynomial.eval_eq_sum_range]
  refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun i _ => ?_)
  rw [← C_pow]
  exact (degreeOf_mul_C_le _ _ _).trans ((degreeOf_coeff_finSuccEquiv g j i).trans (hg _))

private theorem natDegree_sumRest_le {g : MvPolynomial (Fin (n + 1)) F}
    (hg : ∀ i, g.degreeOf i ≤ d) : (sumRest g).natDegree ≤ d :=
  Polynomial.natDegree_sum_le_of_forall_le _ _ fun _ _ =>
    Polynomial.natDegree_map_le.trans ((natDegree_finSuccEquiv g).trans_le (hg 0))

private theorem eval_sumRest (g : MvPolynomial (Fin (n + 1)) F) (a : F) :
    (sumRest g).eval a = hypercubeSum (fixFirst a g) := by
  simp [sumRest, hypercubeSum, Polynomial.eval_finsetSum, eval_fixFirst, eval_eq_eval_mv_eval']

private theorem eval_sumRest_zero_add_one (g : MvPolynomial (Fin (n + 1)) F) :
    (sumRest g).eval 0 + (sumRest g).eval 1 = hypercubeSum g := by
  have h (b : Bool) (x : Fin n → Bool) :
      (fun i => if (Fin.cons b x : Fin (n + 1) → Bool) i then (1 : F) else 0) =
        Fin.cons (if b then 1 else 0) fun i => if x i then 1 else 0 :=
    funext (Fin.cases (by simp) (by simp))
  rw [add_comm, hypercubeSum, sum_tuple_succ, Fintype.sum_bool]
  simp [h, eval_sumRest, eval_fixFirst, hypercubeSum]

theorem soundness [Fintype F] [DecidableEq F] {g : MvPolynomial (Fin n) F}
    (hg : ∀ i, g.degreeOf i ≤ d) (P : List F → F[X]) {c : F} (hc : c ≠ hypercubeSum g) :
    #{r : Fin n → F | verify d P c r = some (eval r g)} ≤ n * d * Fintype.card F ^ (n - 1) := by
  induction n generalizing P c with
  | zero =>
    have h (r : Fin 0 → F) : c ≠ eval r g := hypercubeSum_zero g r ▸ hc
    simp [verify, h]
  | succ n ih =>
    by_cases hP : (P []).natDegree ≤ d ∧ (P []).eval 0 + (P []).eval 1 = c
    · refine card_tuple_succ_le (B := {a | (P []).eval a = (sumRest g).eval a}) ?_ fun a ha => ?_
      · have hne : P [] - sumRest g ≠ 0 := fun h =>
          hc (by rw [← eval_sumRest_zero_add_one, ← sub_eq_zero.mp h, hP.2])
        refine (Polynomial.card_le_degree_of_subset_roots fun a ha => ?_).trans
          ((Polynomial.natDegree_sub_le _ _).trans (max_le hP.1 (natDegree_sumRest_le hg)))
        simpa [Polynomial.mem_roots hne, sub_eq_zero] using ha
      · simpa [verify, hP, eval_fixFirst] using ih (degreeOf_fixFirst_le hg a)
          (fun l => P (a :: l)) (c := (P []).eval a) (by simpa [eval_sumRest] using ha)
    · simp [verify, hP]

theorem natDegree_honest_le {g : MvPolynomial (Fin n) F} (hg : ∀ i, g.degreeOf i ≤ d)
    (l : List F) : (honest g l).natDegree ≤ d := by
  induction n generalizing l with
  | zero => simp [honest]
  | succ n ih =>
    cases l with
    | nil => exact natDegree_sumRest_le hg
    | cons a l => exact ih (degreeOf_fixFirst_le hg a) l

theorem completeness [DecidableEq F] {g : MvPolynomial (Fin n) F} (hg : ∀ i, g.degreeOf i ≤ d)
    (r : Fin n → F) : verify d (honest g) (hypercubeSum g) r = some (eval r g) := by
  induction n with
  | zero => rw [hypercubeSum_zero g r, verify]
  | succ n ih =>
    have h := ih (degreeOf_fixFirst_le hg (r 0)) (Fin.tail r)
    rw [eval_fixFirst, Fin.cons_self_tail, ← eval_sumRest] at h
    rwa [verify, ite_eq_left ⟨natDegree_honest_le hg [], eval_sumRest_zero_add_one g⟩]

/-- The multilinear extension of a nonzero `v` on the hypercube has few zeros. -/
theorem zerocheck [Fintype F] [DecidableEq F] {v : (Fin n → Bool) → F} (hv : v ≠ 0) :
    #{z : Fin n → F | ∑ x, (∏ i, if x i then z i else 1 - z i) * v x = 0} ≤
      n * Fintype.card F ^ (n - 1) := by
  induction n with
  | zero =>
    have h (x) : v x ≠ 0 := fun hx => hv (funext fun y => Subsingleton.elim x y ▸ hx)
    simp [h]
  | succ n ih =>
    have hz (z : Fin (n + 1) → F) :
        ∑ x, (∏ i, if x i then z i else 1 - z i) * v x =
          ∑ x, (∏ i : Fin n, if x i then z i.succ else 1 - z i.succ) *
            ((1 - z 0) * v (Fin.cons false x) + z 0 * v (Fin.cons true x)) := by
      rw [sum_tuple_succ, Fintype.sum_bool, add_comm, ← sum_add_distrib]
      refine sum_congr rfl fun x _ => ?_
      simp only [Fin.prod_univ_succ, Fin.cons_zero, Fin.cons_succ, Bool.false_eq_true, ↓reduceIte]
      ring
    refine (card_tuple_succ_le (k := 1)
      (B := {a | ∀ x, (1 - a) * v (Fin.cons false x) + a * v (Fin.cons true x) = 0}) ?_
      fun a ha => ?_).trans_eq (by simp)
    · refine card_le_one.mpr fun a ha b hb => by_contra fun hab => hv (funext fun y => ?_)
      have h1 := (mem_filter.mp ha).2 (Fin.tail y)
      have h2 := (mem_filter.mp hb).2 (Fin.tail y)
      rw [← Fin.cons_self_tail y, Pi.zero_apply]
      cases y 0
      · exact mul_left_cancel₀ (sub_ne_zero.mpr hab) (by linear_combination a * h2 - b * h1)
      · exact mul_left_cancel₀ (sub_ne_zero.mpr hab)
          (by linear_combination (1 - b) * h1 - (1 - a) * h2)
    · simpa [hz] using ih (v := fun x => (1 - a) * v (Fin.cons false x) + a * v (Fin.cons true x))
        (by simpa [funext_iff] using ha)

end

end SP1Wrap.Sumcheck
