import SP1Wrap.Circuit.KoalaBearChip
import SP1Wrap.Circuit.GnarkSound
import SP1Wrap.Field.KoalaBearExt
import Mathlib.Data.Nat.Size

/-!
Soundness of the KoalaBear chip: when the constraints of an operation are satisfiable, its output
stands for the KoalaBear result. Stored variables have bounds below `2^119`, so no intermediate
value reaches the BLS12-381 modulus.
-/

namespace SP1Wrap.Chip

open Circ Gnark

/-- The KoalaBear element a variable stands for. -/
def Variable.abs (v : Variable) : KB := (v.value.val : KB)

/-- The tracked bound holds. -/
def Variable.Wf (v : Variable) : Prop := v.value.val ≤ v.ub

/-- The invariant of every variable that leaves a chip operation. -/
def Variable.Ok (v : Variable) : Prop := v.Wf ∧ v.ub < 2 ^ 119

/-- The wire holds the canonical representative. -/
def Variable.Canon (v : Variable) : Prop := v.Wf ∧ v.ub < KoalaBear.p

def ExtVariable.abs (e : ExtVariable) : KBExt := ⟨e.c0.abs, e.c1.abs, e.c2.abs, e.c3.abs⟩

def ExtVariable.Ok (e : ExtVariable) : Prop := e.c0.Ok ∧ e.c1.Ok ∧ e.c2.Ok ∧ e.c3.Ok

def ExtVariable.Canon (e : ExtVariable) : Prop := e.c0.Canon ∧ e.c1.Canon ∧ e.c2.Canon ∧ e.c3.Canon

theorem Variable.Canon.ok {v : Variable} (h : v.Canon) : v.Ok :=
  ⟨h.1, lt_trans h.2 (lt_trans KoalaBear.p_lt (by norm_num))⟩

theorem Variable.Canon.val_lt {v : Variable} (h : v.Canon) : v.value.val < KoalaBear.p :=
  lt_of_le_of_lt h.1 h.2

theorem Variable.Canon.abs_val {v : Variable} (h : v.Canon) : v.abs.val = v.value.val :=
  ZMod.val_natCast_of_lt h.val_lt

theorem ExtVariable.Canon.ok {e : ExtVariable} (h : e.Canon) : e.Ok :=
  ⟨h.1.ok, h.2.1.ok, h.2.2.1.ok, h.2.2.2.ok⟩

private theorem val_of_cast {x : Fr} {n : ℕ} (h : x = (n : Fr)) (hn : n < Bls12381.r) :
    x.val = n := by
  rw [h, ZMod.val_natCast_of_lt hn]

private theorem cast_val (x : Fr) : ((x.val : ℕ) : Fr) = x := ZMod.natCast_zmod_val x

theorem rangeCheck_sat {g : Bool} {v : Fr} {n : ℕ} {Q : Unit → Prop}
    (h : (rangeCheck g v n).Sat Q) : v.val < 2 ^ n ∧ Q () := by
  unfold rangeCheck at h
  split_ifs at h
  · simp only [sat_bind, sat_pure] at h
    exact ⟨(toBinary_sat h).1, (toBinary_sat h).2⟩
  · exact h

theorem koalaBearRangeCheck_sat {g : Bool} {v : Fr} {Q : Unit → Prop}
    (h : (koalaBearRangeCheck g v).Sat Q) : v.val < KoalaBear.p ∧ Q () := by
  have hr := Bls12381.r_gt
  simp only [koalaBearRangeCheck, sat_bind, sat_hint, assertIsEqual_sat, isZero_sat] at h
  obtain ⟨low, high, hsum, h⟩ := h
  obtain ⟨hhigh, h⟩ := rangeCheck_sat h
  obtain ⟨hlow, hzero, hQ⟩ := rangeCheck_sat h
  refine ⟨?_, hQ⟩
  have hv : v.val = high.val * 16777216 + low.val := by
    refine val_of_cast ?_ (by omega)
    rw [← hsum]
    push_cast
    rw [cast_val, cast_val]
  by_cases h127 : high.val = 127
  · have hhigh' : high - 127 = 0 := by
      rw [← cast_val high, h127]
      norm_num
    rw [ite_eq_left hhigh', one_mul] at hzero
    rw [hv, h127, hzero, ZMod.val_zero]
    norm_num [KoalaBear.p]
  · rw [hv]
    norm_num [KoalaBear.p]
    omega

/-- A reduction returns the canonical representative of its input. -/
theorem reduceWithMaxBits_sat {g : Bool} {x : Fr} {n : ℕ} {Q : Fr → Prop} (hn : 30 < n)
    (hn' : n ≤ 253) (h : (reduceWithMaxBits g x n).Sat Q) :
    ∃ rem : Fr, rem.val < KoalaBear.p ∧ (rem.val : KB) = (x.val : KB) ∧ Q rem := by
  have hr := Bls12381.r_gt
  have hp := KoalaBear.p_lt
  unfold reduceWithMaxBits at h
  rw [ite_eq_right (by omega)] at h
  simp only [sat_bind, sat_hint, assertIsEqual_sat, sat_pure] at h
  obtain ⟨q, rem, h⟩ := h
  obtain ⟨hq, h⟩ := rangeCheck_sat h
  obtain ⟨hrem, hx, hQ⟩ := koalaBearRangeCheck_sat h
  refine ⟨rem, hrem, ?_, hQ⟩
  have hbound : q.val * KoalaBear.p + rem.val < Bls12381.r := by
    have h1 : q.val * KoalaBear.p + rem.val < 2 ^ (n - 30) * 2 ^ 31 := by
      calc q.val * KoalaBear.p + rem.val < (q.val + 1) * KoalaBear.p := by
            rw [Nat.add_mul, one_mul]; omega
        _ ≤ 2 ^ (n - 30) * KoalaBear.p := Nat.mul_le_mul_right _ hq
        _ ≤ 2 ^ (n - 30) * 2 ^ 31 := Nat.mul_le_mul_left _ hp.le
    have h2 : 2 ^ (n - 30) * 2 ^ 31 ≤ 2 ^ 254 := by
      rw [← pow_add]
      exact Nat.pow_le_pow_right (by norm_num) (by omega)
    omega
  have hv : x.val = q.val * KoalaBear.p + rem.val := by
    refine val_of_cast ?_ hbound
    rw [hx]
    push_cast
    rw [cast_val, cast_val]
  rw [hv]
  push_cast
  rw [ZMod.natCast_self, mul_zero, zero_add]

theorem reduceFast_sat {g : Bool} {x : Variable} {Q : Variable → Prop} (hx : x.Wf)
    (hub : x.ub < 2 ^ 253) (h : (reduceFast g x).Sat Q) :
    ∃ y : Variable, y.Ok ∧ y.abs = x.abs ∧ Q y := by
  unfold reduceFast at h
  split_ifs at h with hsize
  · simp only [sat_bind, sat_pure] at h
    obtain ⟨rem, hrem, habs, hQ⟩ :=
      reduceWithMaxBits_sat (by omega) (Nat.size_le.mpr hub) h
    refine ⟨⟨rem, KoalaBear.p - 1⟩, ⟨?_, ?_⟩, habs, hQ⟩
    · show rem.val ≤ KoalaBear.p - 1
      omega
    · show KoalaBear.p - 1 < 2 ^ 119
      have := KoalaBear.p_lt
      omega
  · exact ⟨x, ⟨hx, Nat.size_le.mp (by omega)⟩, rfl, h⟩

theorem reduceSlow_sat {g : Bool} {x : Variable} {Q : Variable → Prop} (hx : x.Wf)
    (hub : x.ub < 2 ^ 253) (h : (reduceSlow g x).Sat Q) :
    ∃ y : Variable, y.Canon ∧ y.abs = x.abs ∧ Q y := by
  unfold reduceSlow at h
  split_ifs at h with hlt
  · exact ⟨x, ⟨hx, hlt⟩, rfl, h⟩
  · simp only [sat_bind, sat_pure] at h
    have hsize : 30 < x.ub.size := Nat.lt_size.mpr (by have := KoalaBear.p_gt; omega)
    obtain ⟨rem, hrem, habs, hQ⟩ := reduceWithMaxBits_sat hsize (Nat.size_le.mpr hub) h
    refine ⟨⟨rem, KoalaBear.p - 1⟩, ⟨?_, ?_⟩, habs, hQ⟩
    · show rem.val ≤ KoalaBear.p - 1
      omega
    · show KoalaBear.p - 1 < KoalaBear.p
      have := KoalaBear.p_gt
      omega

theorem addRaw_wf {a b : Variable} (ha : a.Wf) (hb : b.Wf) (h : a.ub + b.ub < Bls12381.r) :
    (addRaw a b).Wf ∧ (addRaw a b).abs = a.abs + b.abs := by
  have hv : (a.value + b.value).val = a.value.val + b.value.val :=
    ZMod.val_add_of_lt (lt_of_le_of_lt (Nat.add_le_add ha hb) h)
  refine ⟨?_, ?_⟩
  · show (a.value + b.value).val ≤ a.ub + b.ub
    rw [hv]
    exact Nat.add_le_add ha hb
  · show ((a.value + b.value).val : KB) = _
    rw [hv]
    push_cast
    rfl

theorem mulRaw_wf {a b : Variable} (ha : a.Wf) (hb : b.Wf) (h : a.ub * b.ub < Bls12381.r) :
    (mulRaw a b).Wf ∧ (mulRaw a b).abs = a.abs * b.abs := by
  have hv : (a.value * b.value).val = a.value.val * b.value.val :=
    ZMod.val_mul_of_lt (lt_of_le_of_lt (Nat.mul_le_mul ha hb) h)
  refine ⟨?_, ?_⟩
  · show (a.value * b.value).val ≤ a.ub * b.ub
    rw [hv]
    exact Nat.mul_le_mul ha hb
  · show ((a.value * b.value).val : KB) = _
    rw [hv]
    push_cast
    rfl

theorem mulConstRaw_wf {a : Variable} {c : ℕ} (ha : a.Wf) (hc : c < Bls12381.r)
    (h : a.ub * c < Bls12381.r) :
    (mulConstRaw a c).Wf ∧ (mulConstRaw a c).abs = a.abs * (c : KB) := by
  have hcv : (c : Fr).val = c := ZMod.val_natCast_of_lt hc
  have hv : (a.value * (c : Fr)).val = a.value.val * c := by
    rw [ZMod.val_mul_of_lt (by rw [hcv]; exact lt_of_le_of_lt (Nat.mul_le_mul_right _ ha) h), hcv]
  refine ⟨?_, ?_⟩
  · show (a.value * (c : Fr)).val ≤ a.ub * c
    rw [hv]
    exact Nat.mul_le_mul_right _ ha
  · show ((a.value * (c : Fr)).val : KB) = _
    rw [hv]
    push_cast
    rfl

theorem newFConst_wf {c : ℕ} (hc : c < Bls12381.r) :
    (newFConst c).Wf ∧ (newFConst c).abs = (c : KB) := by
  have hcv : (c : Fr).val = c := ZMod.val_natCast_of_lt hc
  exact ⟨le_of_eq hcv, by show (((c : Fr).val : ℕ) : KB) = _; rw [hcv]⟩

theorem newFConst_canon {c : ℕ} (hc : c < KoalaBear.p) : (newFConst c).Canon :=
  ⟨(newFConst_wf (by have := KoalaBear.p_lt; have := Bls12381.r_gt; omega)).1, hc⟩

theorem newFConst_abs {c : ℕ} (hc : c < KoalaBear.p) : (newFConst c).abs = (c : KB) :=
  (newFConst_wf (by have := KoalaBear.p_lt; have := Bls12381.r_gt; omega)).2

theorem zero_ok : zero.Ok ∧ zero.abs = 0 := by
  refine ⟨⟨?_, by show (0 : ℕ) < 2 ^ 119; norm_num⟩, ?_⟩
  · show (0 : Fr).val ≤ 0
    simp
  · show (((0 : Fr).val : ℕ) : KB) = 0
    simp

theorem addF_sat {g : Bool} {a b : Variable} {Q : Variable → Prop} (ha : a.Ok) (hb : b.Ok)
    (h : (addF g a b).Sat Q) : ∃ y : Variable, y.Ok ∧ y.abs = a.abs + b.abs ∧ Q y := by
  have hr := Bls12381.r_gt
  have hsum : a.ub + b.ub < 2 ^ 120 := by
    have := ha.2
    have := hb.2
    omega
  obtain ⟨hwf, habs⟩ := addRaw_wf ha.1 hb.1 (by omega)
  obtain ⟨y, hy, hyabs, hQ⟩ := reduceFast_sat hwf (by show a.ub + b.ub < 2 ^ 253; omega) h
  exact ⟨y, hy, hyabs.trans habs, hQ⟩

private theorem mul_ub_lt {x y : ℕ} (hx : x < 2 ^ 119) (hy : y < 2 ^ 119) : x * y < 2 ^ 238 := by
  calc x * y < 2 ^ 119 * 2 ^ 119 := Nat.mul_lt_mul'' hx hy
    _ = 2 ^ 238 := by norm_num

theorem mulF_sat {g : Bool} {a b : Variable} {Q : Variable → Prop} (ha : a.Ok) (hb : b.Ok)
    (h : (mulF g a b).Sat Q) : ∃ y : Variable, y.Ok ∧ y.abs = a.abs * b.abs ∧ Q y := by
  have hr := Bls12381.r_gt
  have hprod := mul_ub_lt ha.2 hb.2
  obtain ⟨hwf, habs⟩ := mulRaw_wf ha.1 hb.1 (by omega)
  obtain ⟨y, hy, hyabs, hQ⟩ := reduceFast_sat hwf (by show a.ub * b.ub < 2 ^ 253; omega) h
  exact ⟨y, hy, hyabs.trans habs, hQ⟩

theorem mulFConst_sat {g : Bool} {a : Variable} {c : ℕ} {Q : Variable → Prop} (ha : a.Ok)
    (hc : c < 2 ^ 119) (h : (mulFConst g a c).Sat Q) :
    ∃ y : Variable, y.Ok ∧ y.abs = a.abs * (c : KB) ∧ Q y := by
  have hr := Bls12381.r_gt
  have hprod := mul_ub_lt ha.2 hc
  obtain ⟨hwf, habs⟩ := mulConstRaw_wf (c := c) ha.1 (by omega) (by omega)
  obtain ⟨y, hy, hyabs, hQ⟩ := reduceFast_sat hwf (by show a.ub * c < 2 ^ 253; omega) h
  exact ⟨y, hy, hyabs.trans habs, hQ⟩

theorem negF_sat {g : Bool} {a : Variable} {Q : Variable → Prop} (ha : a.Ok)
    (h : (negF g a).Sat Q) : ∃ y : Variable, y.Ok ∧ y.abs = -a.abs ∧ Q y := by
  have hr := Bls12381.r_gt
  have hp := KoalaBear.p_lt
  have hp0 := KoalaBear.p_prime.pos
  have hub := ha.2
  have hwf : a.value.val ≤ a.ub := ha.1
  unfold negF at h
  set L := (a.ub / KoalaBear.p + 1) * KoalaBear.p with hL
  have hlt : a.ub < L := by
    rw [hL, Nat.mul_comm]
    exact Nat.lt_mul_div_succ a.ub hp0
  have hle : L ≤ a.ub + KoalaBear.p := by
    rw [hL, Nat.add_mul, one_mul]
    have := Nat.div_mul_le_self a.ub KoalaBear.p
    omega
  have hLv : (L : Fr).val = L := ZMod.val_natCast_of_lt (by omega)
  have hv : ((L : Fr) - a.value).val = L - a.value.val := by
    rw [ZMod.val_sub (by rw [hLv]; omega), hLv]
  obtain ⟨y, hy, hyabs, hQ⟩ := reduceFast_sat (x := ⟨(L : Fr) - a.value, L⟩)
    (by show ((L : Fr) - a.value).val ≤ L; rw [hv]; omega) (by show L < 2 ^ 253; omega) h
  refine ⟨y, hy, hyabs.trans ?_, hQ⟩
  show ((((L : Fr) - a.value).val : ℕ) : KB) = -(a.value.val : KB)
  rw [hv, Nat.cast_sub (by omega), hL]
  push_cast
  rw [ZMod.natCast_self, mul_zero, zero_sub]

theorem subF_sat {g : Bool} {a b : Variable} {Q : Variable → Prop} (ha : a.Ok) (hb : b.Ok)
    (h : (subF g a b).Sat Q) : ∃ y : Variable, y.Ok ∧ y.abs = a.abs - b.abs ∧ Q y := by
  simp only [subF, sat_bind] at h
  obtain ⟨nb, hnb, hnbabs, h⟩ := negF_sat hb h
  obtain ⟨y, hy, hyabs, hQ⟩ := addF_sat ha hnb h
  exact ⟨y, hy, by rw [hyabs, hnbabs, sub_eq_add_neg], hQ⟩

private theorem ok_ub {a : Variable} (ha : a.Ok) : a.ub < 2 ^ 253 :=
  lt_trans ha.2 (by norm_num)

theorem assertIsEqualF_sat {g : Bool} {a b : Variable} {Q : Variable × Variable → Prop}
    (ha : a.Ok) (hb : b.Ok) (h : (assertIsEqualF g a b).Sat Q) :
    ∃ a2 b2 : Variable, a2.Canon ∧ b2.Canon ∧ a2.abs = a.abs ∧ b2.abs = b.abs ∧
      a.abs = b.abs ∧ Q (a2, b2) := by
  simp only [assertIsEqualF, sat_bind, assertIsEqual_sat, sat_pure] at h
  obtain ⟨a2, ha2, ha2abs, h⟩ := reduceSlow_sat ha.1 (ok_ub ha) h
  obtain ⟨b2, hb2, hb2abs, heq, hQ⟩ := reduceSlow_sat hb.1 (ok_ub hb) h
  refine ⟨a2, b2, ha2, hb2, ha2abs, hb2abs, ?_, hQ⟩
  rw [← ha2abs, ← hb2abs]
  show ((a2.value.val : ℕ) : KB) = (b2.value.val : KB)
  rw [heq]

theorem assertNotEqualF_sat {g : Bool} {a b : Variable} {Q : Unit → Prop} (ha : a.Ok)
    (hb : b.Ok) (h : (assertNotEqualF g a b).Sat Q) : a.abs ≠ b.abs ∧ Q () := by
  simp only [assertNotEqualF, sat_bind, assertIsDifferent_sat] at h
  obtain ⟨a2, ha2, ha2abs, h⟩ := reduceSlow_sat ha.1 (ok_ub ha) h
  obtain ⟨b2, hb2, hb2abs, hne, hQ⟩ := reduceSlow_sat hb.1 (ok_ub hb) h
  refine ⟨fun heq => hne ?_, hQ⟩
  rw [← ha2abs, ← hb2abs] at heq
  apply ZMod.val_injective
  rw [← ha2.abs_val, ← hb2.abs_val, heq]

theorem invF_sat {g : Bool} {a : Variable} {Q : Variable → Prop} (ha : a.Ok)
    (h : (invF g a).Sat Q) : ∃ y : Variable, y.Ok ∧ a.abs ≠ 0 ∧ y.abs = a.abs⁻¹ ∧ Q y := by
  simp only [invF, sat_bind, sat_hint, sat_pure] at h
  obtain ⟨res, h⟩ := h
  obtain ⟨hres, h⟩ := rangeCheck_sat h
  have hinv : (⟨res, 2147483648⟩ : Variable).Ok :=
    ⟨by show res.val ≤ 2147483648; omega, by show 2147483648 < 2 ^ 119; norm_num⟩
  obtain ⟨prod, hprod, hprodabs, h⟩ := mulF_sat ha hinv h
  have hone := newFConst_canon (c := 1) (by norm_num [KoalaBear.p])
  obtain ⟨_, _, _, _, _, _, heq, hQ⟩ := assertIsEqualF_sat hprod hone.ok h
  rw [hprodabs, newFConst_abs (by norm_num [KoalaBear.p]), Nat.cast_one] at heq
  exact ⟨_, hinv, left_ne_zero_of_mul_eq_one heq, eq_inv_of_mul_eq_one_right heq, hQ⟩

theorem divF_sat {g : Bool} {a b : Variable} {Q : Variable → Prop} (ha : a.Ok) (hb : b.Ok)
    (h : (divF g a b).Sat Q) :
    ∃ y : Variable, y.Ok ∧ b.abs ≠ 0 ∧ y.abs = a.abs / b.abs ∧ Q y := by
  simp only [divF, sat_bind] at h
  obtain ⟨bInv, hbInv, hne, hbInvabs, h⟩ := invF_sat hb h
  obtain ⟨y, hy, hyabs, hQ⟩ := mulF_sat ha hbInv h
  exact ⟨y, hy, hne, by rw [hyabs, hbInvabs, div_eq_mul_inv], hQ⟩

theorem selectF_sat {cond : Fr} {a b : Variable} {Q : Variable → Prop} (ha : a.Ok) (hb : b.Ok)
    (h : (selectF cond a b).Sat Q) :
    ∃ y : Variable, y.Ok ∧ (cond = 0 ∨ cond = 1) ∧
      y.abs = (if cond = 1 then a.abs else b.abs) ∧ Q y := by
  simp only [selectF, sat_bind, select_sat, sat_pure] at h
  obtain ⟨hc, hQ⟩ := h
  refine ⟨_, ⟨?_, ?_⟩, hc, ?_, hQ⟩
  · show (if cond = 1 then a.value else b.value).val ≤ if a.ub < b.ub then b.ub else a.ub
    have := ha.1
    have := hb.1
    unfold Variable.Wf at *
    split_ifs <;> omega
  · show (if a.ub < b.ub then b.ub else a.ub) < 2 ^ 119
    have := ha.2
    have := hb.2
    split_ifs <;> omega
  · show (((if cond = 1 then a.value else b.value).val : ℕ) : KB) = _
    split_ifs <;> rfl

theorem checkBool_sat {a : Variable} {Q : Variable → Prop} (h : (checkBool a).Sat Q) :
    (a.value = 0 ∨ a.value = 1) ∧ Q ⟨a.value, 1⟩ := by
  simp only [checkBool, sat_bind, assertIsEqual_sat, sat_pure] at h
  refine ⟨?_, h.2⟩
  have h0 : a.value * (a.value - 1) = 0 := by linear_combination h.1
  rcases mul_eq_zero.mp h0 with h0 | h0
  · exact .inl h0
  · exact .inr (sub_eq_zero.mp h0)

theorem toBinaryF_sat {g : Bool} {x : Variable} {Q : List Fr → Prop} (hx : x.Ok)
    (h : (toBinaryF g x).Sat Q) : Q (bits x.abs.val 31) := by
  simp only [toBinaryF, sat_bind] at h
  obtain ⟨y, hy, hyabs, h⟩ := reduceSlow_sat hx.1 (ok_ub hx) h
  rw [← hyabs, hy.abs_val]
  exact (toBinary_sat h).2

theorem assertIsEqualE_sat {g : Bool} {a b : ExtVariable}
    {Q : ExtVariable × ExtVariable → Prop} (ha : a.Ok) (hb : b.Ok)
    (h : (assertIsEqualE g a b).Sat Q) :
    ∃ a2 b2 : ExtVariable, a2.Canon ∧ b2.Canon ∧ a2.abs = a.abs ∧ b2.abs = b.abs ∧
      a.abs = b.abs ∧ Q (a2, b2) := by
  obtain ⟨ha0, ha1, ha2, ha3⟩ := ha
  obtain ⟨hb0, hb1, hb2, hb3⟩ := hb
  simp only [assertIsEqualE, sat_bind, sat_pure] at h
  obtain ⟨x0, y0, hx0, hy0, ex0, ey0, e0, h⟩ := assertIsEqualF_sat ha0 hb0 h
  obtain ⟨x1, y1, hx1, hy1, ex1, ey1, e1, h⟩ := assertIsEqualF_sat ha1 hb1 h
  obtain ⟨x2, y2, hx2, hy2, ex2, ey2, e2, h⟩ := assertIsEqualF_sat ha2 hb2 h
  obtain ⟨x3, y3, hx3, hy3, ex3, ey3, e3, h⟩ := assertIsEqualF_sat ha3 hb3 h
  exact ⟨⟨x0, x1, x2, x3⟩, ⟨y0, y1, y2, y3⟩, ⟨hx0, hx1, hx2, hx3⟩, ⟨hy0, hy1, hy2, hy3⟩,
    KBExt.ext ex0 ex1 ex2 ex3, KBExt.ext ey0 ey1 ey2 ey3, KBExt.ext e0 e1 e2 e3, h⟩

theorem selectE_sat {cond : Fr} {a b : ExtVariable} {Q : ExtVariable → Prop} (ha : a.Ok)
    (hb : b.Ok) (h : (selectE cond a b).Sat Q) :
    ∃ y : ExtVariable, y.Ok ∧ (cond = 0 ∨ cond = 1) ∧
      y.abs = (if cond = 1 then a.abs else b.abs) ∧ Q y := by
  obtain ⟨ha0, ha1, ha2, ha3⟩ := ha
  obtain ⟨hb0, hb1, hb2, hb3⟩ := hb
  simp only [selectE, sat_bind, sat_pure] at h
  obtain ⟨y0, hy0, hc, e0, h⟩ := selectF_sat ha0 hb0 h
  obtain ⟨y1, hy1, -, e1, h⟩ := selectF_sat ha1 hb1 h
  obtain ⟨y2, hy2, -, e2, h⟩ := selectF_sat ha2 hb2 h
  obtain ⟨y3, hy3, -, e3, h⟩ := selectF_sat ha3 hb3 h
  refine ⟨⟨y0, y1, y2, y3⟩, ⟨hy0, hy1, hy2, hy3⟩, hc, ?_, h⟩
  split_ifs with h1
  · rw [ite_eq_left h1] at e0 e1 e2 e3
    exact KBExt.ext e0 e1 e2 e3
  · rw [ite_eq_right h1] at e0 e1 e2 e3
    exact KBExt.ext e0 e1 e2 e3

theorem addEF_sat {g : Bool} {a : ExtVariable} {b : Variable} {Q : ExtVariable → Prop}
    (ha : a.Ok) (hb : b.Ok) (h : (addEF g a b).Sat Q) :
    ∃ y : ExtVariable, y.Ok ∧ y.abs = a.abs + KBExt.ofBase b.abs ∧ Q y := by
  obtain ⟨ha0, ha1, ha2, ha3⟩ := ha
  simp only [addEF, sat_bind, sat_pure] at h
  obtain ⟨y0, hy0, e0, h⟩ := addF_sat ha0 hb h
  exact ⟨⟨y0, a.c1, a.c2, a.c3⟩, ⟨hy0, ha1, ha2, ha3⟩,
    KBExt.ext e0 (by simp [ExtVariable.abs]) (by simp [ExtVariable.abs])
      (by simp [ExtVariable.abs]), h⟩

theorem subEF_sat {g : Bool} {a : ExtVariable} {b : Variable} {Q : ExtVariable → Prop}
    (ha : a.Ok) (hb : b.Ok) (h : (subEF g a b).Sat Q) :
    ∃ y : ExtVariable, y.Ok ∧ y.abs = a.abs - KBExt.ofBase b.abs ∧ Q y := by
  obtain ⟨ha0, ha1, ha2, ha3⟩ := ha
  simp only [subEF, sat_bind, sat_pure] at h
  obtain ⟨y0, hy0, e0, h⟩ := subF_sat ha0 hb h
  exact ⟨⟨y0, a.c1, a.c2, a.c3⟩, ⟨hy0, ha1, ha2, ha3⟩,
    KBExt.ext e0 (by simp [ExtVariable.abs]) (by simp [ExtVariable.abs])
      (by simp [ExtVariable.abs]), h⟩

theorem addE_sat {g : Bool} {a b : ExtVariable} {Q : ExtVariable → Prop} (ha : a.Ok)
    (hb : b.Ok) (h : (addE g a b).Sat Q) :
    ∃ y : ExtVariable, y.Ok ∧ y.abs = a.abs + b.abs ∧ Q y := by
  obtain ⟨ha0, ha1, ha2, ha3⟩ := ha
  obtain ⟨hb0, hb1, hb2, hb3⟩ := hb
  simp only [addE, sat_bind, sat_pure] at h
  obtain ⟨y0, hy0, e0, h⟩ := addF_sat ha0 hb0 h
  obtain ⟨y1, hy1, e1, h⟩ := addF_sat ha1 hb1 h
  obtain ⟨y2, hy2, e2, h⟩ := addF_sat ha2 hb2 h
  obtain ⟨y3, hy3, e3, h⟩ := addF_sat ha3 hb3 h
  exact ⟨⟨y0, y1, y2, y3⟩, ⟨hy0, hy1, hy2, hy3⟩, KBExt.ext e0 e1 e2 e3, h⟩

theorem subE_sat {g : Bool} {a b : ExtVariable} {Q : ExtVariable → Prop} (ha : a.Ok)
    (hb : b.Ok) (h : (subE g a b).Sat Q) :
    ∃ y : ExtVariable, y.Ok ∧ y.abs = a.abs - b.abs ∧ Q y := by
  obtain ⟨ha0, ha1, ha2, ha3⟩ := ha
  obtain ⟨hb0, hb1, hb2, hb3⟩ := hb
  simp only [subE, sat_bind, sat_pure] at h
  obtain ⟨y0, hy0, e0, h⟩ := subF_sat ha0 hb0 h
  obtain ⟨y1, hy1, e1, h⟩ := subF_sat ha1 hb1 h
  obtain ⟨y2, hy2, e2, h⟩ := subF_sat ha2 hb2 h
  obtain ⟨y3, hy3, e3, h⟩ := subF_sat ha3 hb3 h
  exact ⟨⟨y0, y1, y2, y3⟩, ⟨hy0, hy1, hy2, hy3⟩, KBExt.ext e0 e1 e2 e3, h⟩

theorem negE_sat {g : Bool} {a : ExtVariable} {Q : ExtVariable → Prop} (ha : a.Ok)
    (h : (negE g a).Sat Q) : ∃ y : ExtVariable, y.Ok ∧ y.abs = -a.abs ∧ Q y := by
  obtain ⟨ha0, ha1, ha2, ha3⟩ := ha
  simp only [negE, sat_bind, sat_pure] at h
  obtain ⟨y0, hy0, e0, h⟩ := negF_sat ha0 h
  obtain ⟨y1, hy1, e1, h⟩ := negF_sat ha1 h
  obtain ⟨y2, hy2, e2, h⟩ := negF_sat ha2 h
  obtain ⟨y3, hy3, e3, h⟩ := negF_sat ha3 h
  exact ⟨⟨y0, y1, y2, y3⟩, ⟨hy0, hy1, hy2, hy3⟩, KBExt.ext e0 e1 e2 e3, h⟩

theorem mulEF_sat {g : Bool} {a : ExtVariable} {b : Variable} {Q : ExtVariable → Prop}
    (ha : a.Ok) (hb : b.Ok) (h : (mulEF g a b).Sat Q) :
    ∃ y : ExtVariable, y.Ok ∧ y.abs = a.abs * KBExt.ofBase b.abs ∧ Q y := by
  obtain ⟨ha0, ha1, ha2, ha3⟩ := ha
  simp only [mulEF, sat_bind, sat_pure] at h
  obtain ⟨y0, hy0, e0, h⟩ := mulF_sat ha0 hb h
  obtain ⟨y1, hy1, e1, h⟩ := mulF_sat ha1 hb h
  obtain ⟨y2, hy2, e2, h⟩ := mulF_sat ha2 hb h
  obtain ⟨y3, hy3, e3, h⟩ := mulF_sat ha3 hb h
  refine ⟨⟨y0, y1, y2, y3⟩, ⟨hy0, hy1, hy2, hy3⟩, ?_, h⟩
  ext <;> simp [ExtVariable.abs, e0, e1, e2, e3]

theorem reduceE_sat {g : Bool} {a : ExtVariable} {Q : ExtVariable → Prop} (ha : a.Ok)
    (h : (reduceE g a).Sat Q) : ∃ y : ExtVariable, y.Canon ∧ y.abs = a.abs ∧ Q y := by
  obtain ⟨ha0, ha1, ha2, ha3⟩ := ha
  simp only [reduceE, sat_bind, sat_pure] at h
  obtain ⟨y0, hy0, e0, h⟩ := reduceSlow_sat ha0.1 (ok_ub ha0) h
  obtain ⟨y1, hy1, e1, h⟩ := reduceSlow_sat ha1.1 (ok_ub ha1) h
  obtain ⟨y2, hy2, e2, h⟩ := reduceSlow_sat ha2.1 (ok_ub ha2) h
  obtain ⟨y3, hy3, e3, h⟩ := reduceSlow_sat ha3.1 (ok_ub ha3) h
  exact ⟨⟨y0, y1, y2, y3⟩, ⟨hy0, hy1, hy2, hy3⟩, KBExt.ext e0 e1 e2 e3, h⟩

private theorem lo_step {x y acc : Variable} {N : ℕ} (hx : x.Ok) (hy : y.Ok) (hacc : acc.Wf)
    (hN : acc.ub ≤ N * 2 ^ 238) (hNb : N ≤ 9) :
    (addRaw acc (mulRaw x y)).Wf ∧ (addRaw acc (mulRaw x y)).ub ≤ (N + 1) * 2 ^ 238 ∧
      (addRaw acc (mulRaw x y)).abs = acc.abs + x.abs * y.abs := by
  have hr := Bls12381.r_gt
  have hprod : x.ub * y.ub < 2 ^ 238 := mul_ub_lt hx.2 hy.2
  obtain ⟨hm, hmabs⟩ := mulRaw_wf hx.1 hy.1 (by omega)
  have hsum : acc.ub + x.ub * y.ub ≤ (N + 1) * 2 ^ 238 := by omega
  obtain ⟨hs, hsabs⟩ := addRaw_wf (b := mulRaw x y) hacc hm (by
    show acc.ub + x.ub * y.ub < Bls12381.r
    omega)
  exact ⟨hs, hsum, by rw [hsabs, hmabs]⟩

private theorem hi_step {x y acc : Variable} {N : ℕ} (hx : x.Ok) (hy : y.Ok) (hacc : acc.Wf)
    (hN : acc.ub ≤ N * 2 ^ 238) (hNb : N ≤ 7) :
    (addRaw acc (mulConstRaw (mulRaw x y) 3)).Wf ∧
      (addRaw acc (mulConstRaw (mulRaw x y) 3)).ub ≤ (N + 3) * 2 ^ 238 ∧
      (addRaw acc (mulConstRaw (mulRaw x y) 3)).abs = acc.abs + x.abs * y.abs * 3 := by
  have hr := Bls12381.r_gt
  have hprod : x.ub * y.ub < 2 ^ 238 := mul_ub_lt hx.2 hy.2
  obtain ⟨hm, hmabs⟩ := mulRaw_wf hx.1 hy.1 (by omega)
  obtain ⟨hc, hcabs⟩ := mulConstRaw_wf (a := mulRaw x y) (c := 3) hm (by omega) (by
    show x.ub * y.ub * 3 < Bls12381.r
    omega)
  have hsum : acc.ub + x.ub * y.ub * 3 ≤ (N + 3) * 2 ^ 238 := by omega
  obtain ⟨hs, hsabs⟩ := addRaw_wf (b := mulConstRaw (mulRaw x y) 3) hacc hc (by
    show acc.ub + x.ub * y.ub * 3 < Bls12381.r
    omega)
  refine ⟨hs, hsum, ?_⟩
  rw [hsabs, hcabs, hmabs]
  norm_num

theorem mulE_sat {g : Bool} {a b : ExtVariable} {Q : ExtVariable → Prop} (ha : a.Ok)
    (hb : b.Ok) (h : (mulE g a b).Sat Q) :
    ∃ y : ExtVariable, y.Ok ∧ y.abs = a.abs * b.abs ∧ Q y := by
  obtain ⟨ha0, ha1, ha2, ha3⟩ := ha
  obtain ⟨hb0, hb1, hb2, hb3⟩ := hb
  obtain ⟨⟨hz, -⟩, hzabs⟩ := zero_ok
  have hz0 : zero.ub ≤ 0 * 2 ^ 238 := by show (0 : ℕ) ≤ _; omega
  simp only [mulE, sat_bind, sat_pure] at h
  obtain ⟨w1, u1, e1⟩ := lo_step ha0 hb0 hz hz0 (by omega)
  obtain ⟨w2, u2, e2⟩ := hi_step ha1 hb3 w1 u1 (by omega)
  obtain ⟨w3, u3, e3⟩ := hi_step ha2 hb2 w2 u2 (by omega)
  obtain ⟨w4, u4, e4⟩ := hi_step ha3 hb1 w3 u3 (by omega)
  obtain ⟨y0, hy0, ey0, h⟩ := reduceFast_sat w4 (by omega) h
  obtain ⟨w1, u1, f1⟩ := lo_step ha0 hb1 hz hz0 (by omega)
  obtain ⟨w2, u2, f2⟩ := lo_step ha1 hb0 w1 u1 (by omega)
  obtain ⟨w3, u3, f3⟩ := hi_step ha2 hb3 w2 u2 (by omega)
  obtain ⟨w4, u4, f4⟩ := hi_step ha3 hb2 w3 u3 (by omega)
  obtain ⟨y1, hy1, ey1, h⟩ := reduceFast_sat w4 (by omega) h
  obtain ⟨w1, u1, g1⟩ := lo_step ha0 hb2 hz hz0 (by omega)
  obtain ⟨w2, u2, g2⟩ := lo_step ha1 hb1 w1 u1 (by omega)
  obtain ⟨w3, u3, g3⟩ := lo_step ha2 hb0 w2 u2 (by omega)
  obtain ⟨w4, u4, g4⟩ := hi_step ha3 hb3 w3 u3 (by omega)
  obtain ⟨y2, hy2, ey2, h⟩ := reduceFast_sat w4 (by omega) h
  obtain ⟨w1, u1, k1⟩ := lo_step ha0 hb3 hz hz0 (by omega)
  obtain ⟨w2, u2, k2⟩ := lo_step ha1 hb2 w1 u1 (by omega)
  obtain ⟨w3, u3, k3⟩ := lo_step ha2 hb1 w2 u2 (by omega)
  obtain ⟨w4, u4, k4⟩ := lo_step ha3 hb0 w3 u3 (by omega)
  obtain ⟨y3, hy3, ey3, h⟩ := reduceFast_sat w4 (by omega) h
  refine ⟨⟨y0, y1, y2, y3⟩, ⟨hy0, hy1, hy2, hy3⟩, ?_, h⟩
  ext
  · show y0.abs = _
    rw [ey0, e4, e3, e2, e1, hzabs]
    simp only [ExtVariable.abs, KBExt.mul_c0]
    ring
  · show y1.abs = _
    rw [ey1, f4, f3, f2, f1, hzabs]
    simp only [ExtVariable.abs, KBExt.mul_c1]
    ring
  · show y2.abs = _
    rw [ey2, g4, g3, g2, g1, hzabs]
    simp only [ExtVariable.abs, KBExt.mul_c2]
    ring
  · show y3.abs = _
    rw [ey3, k4, k3, k2, k1, hzabs]
    simp only [ExtVariable.abs, KBExt.mul_c3]
    ring

theorem newEConst_one : (newEConst 1 0 0 0).Canon ∧ (newEConst 1 0 0 0).abs = 1 := by
  have h1 : (1 : ℕ) < KoalaBear.p := by norm_num [KoalaBear.p]
  have h0 : (0 : ℕ) < KoalaBear.p := by norm_num [KoalaBear.p]
  refine ⟨⟨newFConst_canon h1, newFConst_canon h0, newFConst_canon h0, newFConst_canon h0⟩, ?_⟩
  ext <;> simp [ExtVariable.abs, newEConst, newFConst_abs h1, newFConst_abs h0]

theorem invE_sat {g : Bool} {a : ExtVariable} {Q : ExtVariable → Prop} (ha : a.Ok)
    (h : (invE g a).Sat Q) :
    ∃ y : ExtVariable, y.Ok ∧ a.abs ≠ 0 ∧ y.abs = a.abs⁻¹ ∧ Q y := by
  simp only [invE, sat_bind, sat_hint, sat_pure] at h
  obtain ⟨r0, r1, r2, r3, h⟩ := h
  obtain ⟨h0, h⟩ := rangeCheck_sat h
  obtain ⟨h1, h⟩ := rangeCheck_sat h
  obtain ⟨h2, h⟩ := rangeCheck_sat h
  obtain ⟨h3, h⟩ := rangeCheck_sat h
  have hok : ∀ {x : Fr}, x.val < 2 ^ 31 → (⟨x, 2147483648⟩ : Variable).Ok := fun {x} hx =>
    ⟨by show x.val ≤ 2147483648; omega, by show 2147483648 < 2 ^ 119; norm_num⟩
  have hout : (⟨⟨r0, 2147483648⟩, ⟨r1, 2147483648⟩, ⟨r2, 2147483648⟩,
      ⟨r3, 2147483648⟩⟩ : ExtVariable).Ok := ⟨hok h0, hok h1, hok h2, hok h3⟩
  obtain ⟨prod, hprod, hprodabs, h⟩ := mulE_sat ha hout h
  obtain ⟨_, _, _, _, _, _, heq, hQ⟩ := assertIsEqualE_sat hprod newEConst_one.1.ok h
  rw [hprodabs, newEConst_one.2] at heq
  exact ⟨_, hout, left_ne_zero_of_mul_eq_one heq, eq_inv_of_mul_eq_one_right heq, hQ⟩

theorem divE_sat {g : Bool} {a b : ExtVariable} {Q : ExtVariable → Prop} (ha : a.Ok)
    (hb : b.Ok) (h : (divE g a b).Sat Q) :
    ∃ y : ExtVariable, y.Ok ∧ b.abs ≠ 0 ∧ y.abs = a.abs / b.abs ∧ Q y := by
  simp only [divE, sat_bind] at h
  obtain ⟨bInv, hbInv, hne, hbInvabs, h⟩ := invE_sat hb h
  obtain ⟨y, hy, hyabs, hQ⟩ := mulE_sat ha hbInv h
  exact ⟨y, hy, hne, by rw [hyabs, hbInvabs, div_eq_mul_inv], hQ⟩

theorem divEF_sat {g : Bool} {a : ExtVariable} {b : Variable} {Q : ExtVariable → Prop}
    (ha : a.Ok) (hb : b.Ok) (h : (divEF g a b).Sat Q) :
    ∃ y : ExtVariable, y.Ok ∧ b.abs ≠ 0 ∧ y.abs = a.abs * KBExt.ofBase b.abs⁻¹ ∧ Q y := by
  simp only [divEF, sat_bind] at h
  obtain ⟨bInv, hbInv, hne, hbInvabs, h⟩ := invF_sat hb h
  obtain ⟨y, hy, hyabs, hQ⟩ := mulEF_sat ha hbInv h
  exact ⟨y, hy, hne, by rw [hyabs, hbInvabs], hQ⟩

end SP1Wrap.Chip
