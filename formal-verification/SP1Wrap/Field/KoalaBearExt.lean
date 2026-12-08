import SP1Wrap.Field.Prime
import Mathlib.NumberTheory.LegendreSymbol.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.FieldSimp

/-! `KBExt` is a field: `x^4 - 3` is irreducible over KoalaBear. -/

namespace SP1Wrap

namespace KBExt

@[simp] theorem zero_c0 : (0 : KBExt).c0 = 0 := rfl
@[simp] theorem zero_c1 : (0 : KBExt).c1 = 0 := rfl
@[simp] theorem zero_c2 : (0 : KBExt).c2 = 0 := rfl
@[simp] theorem zero_c3 : (0 : KBExt).c3 = 0 := rfl
@[simp] theorem one_c0 : (1 : KBExt).c0 = 1 := rfl
@[simp] theorem one_c1 : (1 : KBExt).c1 = 0 := rfl
@[simp] theorem one_c2 : (1 : KBExt).c2 = 0 := rfl
@[simp] theorem one_c3 : (1 : KBExt).c3 = 0 := rfl
@[simp] theorem add_c0 (a b : KBExt) : (a + b).c0 = a.c0 + b.c0 := rfl
@[simp] theorem add_c1 (a b : KBExt) : (a + b).c1 = a.c1 + b.c1 := rfl
@[simp] theorem add_c2 (a b : KBExt) : (a + b).c2 = a.c2 + b.c2 := rfl
@[simp] theorem add_c3 (a b : KBExt) : (a + b).c3 = a.c3 + b.c3 := rfl
@[simp] theorem neg_c0 (a : KBExt) : (-a).c0 = -a.c0 := rfl
@[simp] theorem neg_c1 (a : KBExt) : (-a).c1 = -a.c1 := rfl
@[simp] theorem neg_c2 (a : KBExt) : (-a).c2 = -a.c2 := rfl
@[simp] theorem neg_c3 (a : KBExt) : (-a).c3 = -a.c3 := rfl
@[simp] theorem sub_c0 (a b : KBExt) : (a - b).c0 = a.c0 - b.c0 := rfl
@[simp] theorem sub_c1 (a b : KBExt) : (a - b).c1 = a.c1 - b.c1 := rfl
@[simp] theorem sub_c2 (a b : KBExt) : (a - b).c2 = a.c2 - b.c2 := rfl
@[simp] theorem sub_c3 (a b : KBExt) : (a - b).c3 = a.c3 - b.c3 := rfl
@[simp] theorem mul_c0 (a b : KBExt) :
    (a * b).c0 = a.c0 * b.c0 + 3 * (a.c1 * b.c3 + a.c2 * b.c2 + a.c3 * b.c1) := rfl
@[simp] theorem mul_c1 (a b : KBExt) :
    (a * b).c1 = a.c0 * b.c1 + a.c1 * b.c0 + 3 * (a.c2 * b.c3 + a.c3 * b.c2) := rfl
@[simp] theorem mul_c2 (a b : KBExt) :
    (a * b).c2 = a.c0 * b.c2 + a.c1 * b.c1 + a.c2 * b.c0 + 3 * (a.c3 * b.c3) := rfl
@[simp] theorem mul_c3 (a b : KBExt) :
    (a * b).c3 = a.c0 * b.c3 + a.c1 * b.c2 + a.c2 * b.c1 + a.c3 * b.c0 := rfl
@[simp] theorem ofBase_c0 (a : KB) : (ofBase a).c0 = a := rfl
@[simp] theorem ofBase_c1 (a : KB) : (ofBase a).c1 = 0 := rfl
@[simp] theorem ofBase_c2 (a : KB) : (ofBase a).c2 = 0 := rfl
@[simp] theorem ofBase_c3 (a : KB) : (ofBase a).c3 = 0 := rfl

instance : CommRing KBExt where
  add := (· + ·)
  zero := 0
  neg := Neg.neg
  sub := Sub.sub
  mul := (· * ·)
  one := 1
  nsmul := nsmulRec
  zsmul := zsmulRec
  add_assoc a b c := by ext <;> simp <;> ring
  zero_add a := by ext <;> simp
  add_zero a := by ext <;> simp
  add_comm a b := by ext <;> simp <;> ring
  neg_add_cancel a := by ext <;> simp
  sub_eq_add_neg a b := by ext <;> simp <;> ring
  left_distrib a b c := by ext <;> simp <;> ring
  right_distrib a b c := by ext <;> simp <;> ring
  zero_mul a := by ext <;> simp
  mul_zero a := by ext <;> simp
  mul_assoc a b c := by ext <;> simp <;> ring
  one_mul a := by ext <;> simp
  mul_one a := by ext <;> simp
  mul_comm a b := by ext <;> simp <;> ring

private theorem neg_one_ne_one : (-1 : KB) ≠ 1 := by
  unfold KB KoalaBear.p
  reduce_mod_char
  decide

theorem three_not_square : ¬IsSquare (3 : KB) := by
  have h3 : (3 : KB) ≠ 0 := by
    unfold KB KoalaBear.p
    reduce_mod_char
    decide
  have hpow : (3 : KB) ^ (KoalaBear.p / 2) = -1 := by
    unfold KB KoalaBear.p
    norm_num
    reduce_mod_char
  rw [ZMod.euler_criterion KoalaBear.p h3, hpow]
  exact neg_one_ne_one

theorem neg_three_not_square : ¬IsSquare (-3 : KB) := by
  have h3 : (-3 : KB) ≠ 0 := by
    unfold KB KoalaBear.p
    reduce_mod_char
    decide
  have hpow : (-3 : KB) ^ (KoalaBear.p / 2) = -1 := by
    unfold KB KoalaBear.p
    norm_num
    reduce_mod_char
  rw [ZMod.euler_criterion KoalaBear.p h3, hpow]
  exact neg_one_ne_one

private theorem eq_zero_of_sq_eq {c u v : KB} (hc : ¬IsSquare c) (h : u * u = c * (v * v)) :
    u = 0 ∧ v = 0 := by
  have hv : v = 0 := by
    by_contra hv
    exact hc ⟨u / v, by field_simp; linear_combination -h⟩
  subst hv
  simpa using h

/-- First coordinate of the relative norm of `a` in `KB[y]/(y² - 3)`. -/
def n0 (a : KBExt) : KB := a.c0 * a.c0 + 3 * (a.c2 * a.c2) - 6 * (a.c1 * a.c3)

/-- Second coordinate of the relative norm of `a` in `KB[y]/(y² - 3)`. -/
def n1 (a : KBExt) : KB := 2 * (a.c0 * a.c2) - a.c1 * a.c1 - 3 * (a.c3 * a.c3)

/-- The norm of `a` down to `KB`. -/
def norm (a : KBExt) : KB := n0 a * n0 a - 3 * (n1 a * n1 a)

theorem inv_c0 (a : KBExt) : a⁻¹.c0 = (norm a)⁻¹ * (a.c0 * n0 a - 3 * (a.c2 * n1 a)) := rfl
theorem inv_c1 (a : KBExt) : a⁻¹.c1 = (norm a)⁻¹ * (3 * (a.c3 * n1 a) - a.c1 * n0 a) := rfl
theorem inv_c2 (a : KBExt) : a⁻¹.c2 = (norm a)⁻¹ * (a.c2 * n0 a - a.c0 * n1 a) := rfl
theorem inv_c3 (a : KBExt) : a⁻¹.c3 = (norm a)⁻¹ * (a.c1 * n1 a - a.c3 * n0 a) := rfl

theorem norm_ne_zero {a : KBExt} (ha : a ≠ 0) : norm a ≠ 0 := by
  intro h
  apply ha
  obtain ⟨h0, h1⟩ := eq_zero_of_sq_eq three_not_square (sub_eq_zero.mp h)
  unfold n0 at h0
  unfold n1 at h1
  obtain ⟨hs, ht⟩ := eq_zero_of_sq_eq (c := -3) (u := a.c0 * a.c0 - 3 * (a.c2 * a.c2))
    (v := a.c1 * a.c1 - 3 * (a.c3 * a.c3)) neg_three_not_square (by
      linear_combination
        (a.c0 * a.c0 + 3 * (a.c2 * a.c2) + 6 * (a.c1 * a.c3)) * h0 +
          (-3 * (2 * (a.c0 * a.c2) + a.c1 * a.c1 + 3 * (a.c3 * a.c3))) * h1)
  obtain ⟨h0', h2'⟩ := eq_zero_of_sq_eq three_not_square (sub_eq_zero.mp hs)
  obtain ⟨h1', h3'⟩ := eq_zero_of_sq_eq three_not_square (sub_eq_zero.mp ht)
  ext <;> assumption

instance : Field KBExt where
  inv := Inv.inv
  exists_pair_ne := ⟨0, 1, fun h => zero_ne_one (congrArg c0 h)⟩
  mul_inv_cancel a ha := by
    have hd : (norm a)⁻¹ * norm a = 1 := inv_mul_cancel₀ (norm_ne_zero ha)
    unfold norm n0 n1 at hd
    ext
    · simp only [mul_c0, inv_c0, inv_c1, inv_c2, inv_c3, one_c0, norm, n0, n1]
      linear_combination hd
    · simp only [mul_c1, inv_c0, inv_c1, inv_c2, inv_c3, one_c1, norm, n0, n1]
      ring
    · simp only [mul_c2, inv_c0, inv_c1, inv_c2, inv_c3, one_c2, norm, n0, n1]
      ring
    · simp only [mul_c3, inv_c0, inv_c1, inv_c2, inv_c3, one_c3, norm, n0, n1]
      ring
  inv_zero := by
    ext <;> simp [inv_c0, inv_c1, inv_c2, inv_c3, norm, n0, n1]
  nnqsmul := _
  nnqsmul_def := fun _ _ => rfl
  qsmul := _
  qsmul_def := fun _ _ => rfl

end KBExt

end SP1Wrap
