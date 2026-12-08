import SP1Wrap.Protocol.Sumcheck

/-!
One iteration of the loop over `round_proofs` in `verify_logup_gkr`
(`crates/hypercube/src/logup_gkr/verifier.rs`) as an interactive protocol. It reduces claims
about one layer of the fraction tree (`layer_transition` in `execution.rs`) to claims about the
next layer. Soundness with error `(3 * m + 2) / |F|`, and completeness. The sumcheck binds the
last variable first, so its challenges are the point `p` in reverse.
-/

namespace SP1Wrap.Gkr

open Finset MvPolynomial
open scoped Polynomial

noncomputable section

variable {R F : Type*} [CommRing R] [Field F] {m : ℕ}

def eq (x z : Fin m → R) : R := ∏ i, (x i * z i + (1 - x i) * (1 - z i))

/-- The multilinear extension of the table `v` at `z`. -/
def mle (v : (Fin m → Bool) → R) (z : Fin m → R) : R :=
  ∑ x, eq (fun i => if x i then 1 else 0) z * v x

/-- The numerator of `N' / D'` at `(x, 0)` plus `N' / D'` at `(x, 1)`. -/
def num (N' D' : (Fin (m + 1) → Bool) → F) (x : Fin m → Bool) : F :=
  N' (Fin.snoc x false) * D' (Fin.snoc x true) + N' (Fin.snoc x true) * D' (Fin.snoc x false)

def den (D' : (Fin (m + 1) → Bool) → F) (x : Fin m → Bool) : F :=
  D' (Fin.snoc x false) * D' (Fin.snoc x true)

/-- `numerator_0`, `numerator_1`, `denominator_0` and `denominator_1` of a round proof. -/
@[ext]
structure Openings (F : Type*) where
  n0 : F
  n1 : F
  d0 : F
  d1 : F

/-- The values of `N'` and `D'` at `(p, 0)` and `(p, 1)`. -/
def openings (N' D' : (Fin (m + 1) → Bool) → F) (p : Fin m → F) : Openings F :=
  ⟨mle N' (Fin.snoc p 0), mle N' (Fin.snoc p 1), mle D' (Fin.snoc p 0), mle D' (Fin.snoc p 1)⟩

/-- The claims at `(p, rho)` after one round, or `none` if a check fails. -/
def round [DecidableEq F] (z : Fin m → F) (a b lam : F) (P : List F → F[X]) (p : Fin m → F)
    (o : Openings F) (rho : F) : Option (F × F) :=
  if Sumcheck.verify 3 P (a * lam + b) (p ∘ Fin.rev) =
      some (eq p z * ((o.n0 * o.d1 + o.n1 * o.d0) * lam + o.d0 * o.d1)) then
    some (o.n0 + (o.n1 - o.n0) * rho, o.d0 + (o.d1 - o.d0) * rho)
  else none

/-- The polynomial in `x` that the sumcheck of a round sums. -/
def roundPoly (N' D' : (Fin (m + 1) → Bool) → F) (z : Fin m → F) (lam : F) :
    MvPolynomial (Fin m) F :=
  let N (b : Bool) : MvPolynomial (Fin m) F := mle (fun x => C (N' (Fin.snoc x b))) X
  let D (b : Bool) : MvPolynomial (Fin m) F := mle (fun x => C (D' (Fin.snoc x b))) X
  eq X (fun i => C (z i)) * ((N false * D true + N true * D false) * C lam + D false * D true)

private theorem card_prod_le {α β : Type*} [Fintype α] [Fintype β] [DecidableEq α]
    {p : α × β → Prop} [DecidablePred p] {B : Finset α} {j k : ℕ} (hB : #B ≤ j)
    (h : ∀ a ∉ B, #{b | p (a, b)} ≤ k) :
    #{t | p t} ≤ j * Fintype.card β + Fintype.card α * k :=
  calc #{t | p t} = ∑ a, #{b | p (a, b)} := by simp only [card_filter, Fintype.sum_prod_type]
    _ ≤ ∑ a, ((if a ∈ B then Fintype.card β else 0) + k) := sum_le_sum fun a _ => by
        by_cases ha : a ∈ B
        · simpa [ha] using (card_le_univ _).trans (le_add_right le_rfl)
        · simpa [ha] using h a ha
    _ = #B * Fintype.card β + Fintype.card α * k := by simp [sum_add_distrib]
    _ ≤ j * Fintype.card β + Fintype.card α * k := by gcongr

private theorem line_inj {a b a' b' s t : F} (hst : s ≠ t) (hs : b + a * s = b' + a' * s)
    (ht : b + a * t = b' + a' * t) : a = a' ∧ b = b' := by
  obtain rfl : a = a' := mul_right_cancel₀ (sub_ne_zero.mpr hst) (by linear_combination hs - ht)
  exact ⟨rfl, by linear_combination hs⟩

private theorem mle_bool (v : (Fin m → Bool) → R) (y : Fin m → Bool) :
    mle v (fun i => if y i then 1 else 0) = v y := by
  rw [mle, Fintype.sum_eq_single y fun x hx => ?_, eq, prod_eq_one fun i _ => ?_, one_mul]
  · cases y i <;> simp
  · obtain ⟨i, hi⟩ := Function.ne_iff.mp hx
    exact mul_eq_zero_of_left (prod_eq_zero (mem_univ i)
      (by cases hx : x i <;> cases hy : y i <;> simp_all)) _

private theorem mle_snoc (v : (Fin (m + 1) → Bool) → R) (p : Fin m → R) (t : R) :
    mle v (Fin.snoc p t) = mle (fun x => v (Fin.snoc x false)) p +
      (mle (fun x => v (Fin.snoc x true)) p - mle (fun x => v (Fin.snoc x false)) p) * t := by
  simp only [mle, eq, ← (Fin.snocEquiv fun _ => Bool).sum_comp, Fintype.sum_prod_type,
    Fintype.sum_bool, Fin.snocEquiv_apply, Fin.prod_univ_castSucc, Fin.snoc_castSucc,
    Fin.snoc_last, sum_mul, ← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun x _ => ?_
  simp only [ite_mul, one_mul, zero_mul, ↓reduceIte, sub_self, add_zero, Bool.false_eq_true,
    sub_zero, zero_add]
  ring

private theorem opening_inj {v : (Fin (m + 1) → Bool) → F} {p : Fin m → F} {u0 u1 s t : F}
    (hst : s ≠ t) (hs : u0 + (u1 - u0) * s = mle v (Fin.snoc p s))
    (ht : u0 + (u1 - u0) * t = mle v (Fin.snoc p t)) :
    u0 = mle v (Fin.snoc p 0) ∧ u1 = mle v (Fin.snoc p 1) := by
  rw [mle_snoc] at hs ht
  obtain ⟨h1, h0⟩ := line_inj hst hs ht
  simp only [mle_snoc, mul_zero, add_zero, mul_one, add_sub_cancel]
  exact ⟨h0, by linear_combination h1 + h0⟩

private theorem eval_eq_C (p z : Fin m → F) : eval p (eq X fun i => C (z i)) = eq p z := by
  simp [eq]

private theorem eval_mle_C (v : (Fin m → Bool) → F) (p : Fin m → F) :
    eval p (mle (fun x => C (v x)) X) = mle v p := by
  simp only [mle, eq, map_sum, map_mul, map_prod, map_add, map_sub, map_one, eval_X, eval_C,
    MonoidWithZeroHom.map_ite_one_zero]

private theorem degreeOf_eq_le (a b : Fin m → MvPolynomial (Fin m) F) (i : Fin m) :
    degreeOf i (eq a b) ≤ ∑ j, (degreeOf i (a j) + degreeOf i (b j)) :=
  (degreeOf_prod_le _ _ _).trans (sum_le_sum fun j _ => (degreeOf_add_le _ _ _).trans
    (max_le (degreeOf_mul_le _ _ _) ((degreeOf_mul_le _ _ _).trans (add_le_add
      ((degreeOf_sub_le _ _ _).trans (by simp)) ((degreeOf_sub_le _ _ _).trans (by simp))))))

private theorem degreeOf_mle_le (v : (Fin m → Bool) → F) (i : Fin m) :
    degreeOf i (mle (fun x => C (v x)) X) ≤ 1 :=
  (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun x _ => (degreeOf_mul_C_le _ _ _).trans
    ((degreeOf_eq_le _ _ i).trans_eq (by simp [apply_ite (degreeOf i), degreeOf_X])))

private theorem degreeOf_roundPoly_le (N' D' : (Fin (m + 1) → Bool) → F) (z : Fin m → F)
    (lam : F) (i : Fin m) : degreeOf i (roundPoly N' D' z lam) ≤ 3 := by
  have h (v w : (Fin m → Bool) → F) :
      degreeOf i (mle (fun x => C (v x)) X * mle (fun x => C (w x)) X) ≤ 2 :=
    (degreeOf_mul_le _ _ _).trans (add_le_add (degreeOf_mle_le v i) (degreeOf_mle_le w i))
  exact (degreeOf_mul_le _ _ _).trans (add_le_add
    ((degreeOf_eq_le _ _ i).trans_eq (by simp [degreeOf_X, degreeOf_C]))
    ((degreeOf_add_le _ _ _).trans (max_le ((degreeOf_mul_C_le _ _ _).trans
      ((degreeOf_add_le _ _ _).trans (max_le (h _ _) (h _ _)))) (h _ _))))

private theorem degreeOf_rename_rev_le {g : MvPolynomial (Fin m) F} {d : ℕ}
    (hg : ∀ i, degreeOf i g ≤ d) (i : Fin m) : degreeOf i (rename Fin.rev g) ≤ d := by
  rw [← Fin.rev_rev i, degreeOf_rename_of_injective Fin.rev_injective]
  exact hg _

private theorem hypercubeSum_rename_rev (g : MvPolynomial (Fin m) F) :
    Sumcheck.hypercubeSum (rename Fin.rev g) = Sumcheck.hypercubeSum g := by
  simp only [Sumcheck.hypercubeSum, eval_rename]
  exact (Fin.revPerm.arrowCongr (Equiv.refl Bool)).sum_comp
    fun x => eval (fun i => if x i then 1 else 0) g

private theorem hypercubeSum_roundPoly (N' D' : (Fin (m + 1) → Bool) → F) (z : Fin m → F)
    (lam : F) :
    Sumcheck.hypercubeSum (roundPoly N' D' z lam) =
      mle (num N' D') z * lam + mle (den D') z := by
  simp only [Sumcheck.hypercubeSum, roundPoly, map_mul, map_add, eval_C, eval_eq_C, eval_mle_C,
    mle_bool]
  simp only [mle, num, den, sum_mul, ← sum_add_distrib]
  exact sum_congr rfl fun x _ => by ring

private theorem eval_roundPoly (N' D' : (Fin (m + 1) → Bool) → F) (z p : Fin m → F) (lam : F) :
    eval p (roundPoly N' D' z lam) =
      eq p z * (((openings N' D' p).n0 * (openings N' D' p).d1 +
        (openings N' D' p).n1 * (openings N' D' p).d0) * lam +
        (openings N' D' p).d0 * (openings N' D' p).d1) := by
  simp [roundPoly, openings, eval_eq_C, eval_mle_C, mle_snoc]

/-- Wrong claims pass the batching for at most one `lam`. -/
theorem card_batch_le_one [Fintype F] [DecidableEq F] {a b a' b' : F} (h : ¬(a = a' ∧ b = b')) :
    #{lam | a * lam + b = a' * lam + b'} ≤ 1 :=
  card_le_one.mpr fun _ hs _ ht => by_contra fun hst => h (line_inj hst
    (by linear_combination (mem_filter.mp hs).2) (by linear_combination (mem_filter.mp ht).2))

/-- A wrong sum passes the sumcheck with the true final claim for few points `p`. -/
theorem card_sumcheck_le [Fintype F] [DecidableEq F] (N' D' : (Fin (m + 1) → Bool) → F)
    (z : Fin m → F) (lam : F) (P : List F → F[X]) {c : F}
    (hc : c ≠ mle (num N' D') z * lam + mle (den D') z) :
    #{p | Sumcheck.verify 3 P c (p ∘ Fin.rev) = some (eval p (roundPoly N' D' z lam))} ≤
      m * 3 * Fintype.card F ^ (m - 1) := by
  refine (card_le_card_of_injOn (· ∘ Fin.rev) (fun p hp => ?_)
    Fin.rev_surjective.injective_comp_right.injOn).trans (Sumcheck.soundness
      (degreeOf_rename_rev_le (degreeOf_roundPoly_le N' D' z lam)) P
      (hypercubeSum_rename_rev (roundPoly N' D' z lam) ▸ hypercubeSum_roundPoly N' D' z lam ▸ hc))
  simpa [eval_rename, Function.comp_assoc, Fin.rev_involutive.comp_self] using hp

/-- Wrong openings give two true claims for at most one `rho`. -/
theorem card_openings_le_one [Fintype F] [DecidableEq F] (N' D' : (Fin (m + 1) → Bool) → F)
    (p : Fin m → F) {o : Openings F} (h : o ≠ openings N' D' p) :
    #{rho | o.n0 + (o.n1 - o.n0) * rho = mle N' (Fin.snoc p rho) ∧
      o.d0 + (o.d1 - o.d0) * rho = mle D' (Fin.snoc p rho)} ≤ 1 := by
  refine card_le_one.mpr fun s hs t ht => by_contra fun hst => h ?_
  obtain ⟨hs1, hs2⟩ := (mem_filter.mp hs).2
  obtain ⟨ht1, ht2⟩ := (mem_filter.mp ht).2
  obtain ⟨hn0, hn1⟩ := opening_inj hst hs1 ht1
  obtain ⟨hd0, hd1⟩ := opening_inj hst hs2 ht2
  exact Openings.ext hn0 hn1 hd0 hd1

theorem soundness [Fintype F] [DecidableEq F] {N' D' : (Fin (m + 1) → Bool) → F}
    {z : Fin m → F} {a b : F} (h : ¬(a = mle (num N' D') z ∧ b = mle (den D') z))
    (P : F → List F → F[X]) (o : F → (Fin m → F) → Openings F) :
    #{(lam, p, rho) : F × (Fin m → F) × F | round z a b lam (P lam) p (o lam p) rho =
      some (mle N' (Fin.snoc p rho), mle D' (Fin.snoc p rho))} ≤
      (3 * m + 2) * Fintype.card F ^ (m + 1) := by
  refine (card_prod_le (card_batch_le_one h) fun lam hlam =>
    card_prod_le (k := 1) (card_sumcheck_le N' D' z lam (P lam) (by simpa using hlam))
      fun p hp => ?_).trans_eq ?_
  · simp only [round]
    split_ifs with hv
    · refine (card_le_card fun rho hrho => ?_).trans
        (card_openings_le_one N' D' p (o := o lam p) fun ho => hp ?_)
      · simpa using hrho
      · simpa [eval_roundPoly, ← ho] using hv
    · simp
  · rw [Fintype.card_prod, Fintype.card_pi_const]
    cases m with
    | zero => ring
    | succ n => rw [Nat.add_sub_cancel]; ring

theorem completeness [DecidableEq F] (N' D' : (Fin (m + 1) → Bool) → F) (z p : Fin m → F)
    (lam rho : F) :
    round z (mle (num N' D') z) (mle (den D') z) lam
      (Sumcheck.honest (rename Fin.rev (roundPoly N' D' z lam))) p (openings N' D' p) rho =
      some (mle N' (Fin.snoc p rho), mle D' (Fin.snoc p rho)) := by
  have h := Sumcheck.completeness
    (degreeOf_rename_rev_le (degreeOf_roundPoly_le N' D' z lam)) (p ∘ Fin.rev)
  rw [hypercubeSum_rename_rev, hypercubeSum_roundPoly, eval_rename, Function.comp_assoc,
    Fin.rev_involutive.comp_self, Function.comp_id, eval_roundPoly] at h
  rw [round, ite_eq_left h]
  simp [openings, mle_snoc]

end

end SP1Wrap.Gkr
