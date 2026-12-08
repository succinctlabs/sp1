import SP1Wrap.Field.Bits
import Mathlib.Data.Nat.Digits.Defs

/-!
Models `reduce_31` and `split_32`, which pack KoalaBear elements into a BLS12-381 scalar and
back: the circuit versions in `crates/recursion/circuit/src/challenger.rs` and the native ones in
Plonky3 `p3-field/src/helpers.rs`.

Proves that the circuit and native versions agree, that `reduce31` of at most 8 elements does not
wrap around and is injective on lists of the same length, and that `split32` has a collision.
-/

namespace SP1Wrap.Outer

/-- Native `reduce_31`. -/
def reduce31 : List KB → Fr
  | [] => 0
  | a :: l => reduce31 l * 2 ^ 31 + (a.val : Fr)

/-- Circuit `reduce_31`, which carries `(result, power)` through the loop. -/
def reduce31Circuit (vals : List KB) : Fr :=
  (vals.foldl (fun (acc : Fr × Fr) val => (acc.1 + (val.val : Fr) * acc.2, acc.2 * 2 ^ 31))
    (0, 1)).1

/-- Native `split_32`: the `n` low base `2^64` digits of `v`, each reduced into `KB`. -/
def split32 (v : Fr) (n : ℕ) : List KB :=
  (List.range n).map fun i => ((v.val / 2 ^ (64 * i) % 2 ^ 64 : ℕ) : KB)

/-- Circuit `split_32`. -/
def split32Circuit (v : Fr) (n : ℕ) : List KB :=
  let bs := bits v.val 256
  (List.range n).map fun i =>
    (List.range 64).foldl
      (fun result j => if bs[i * 64 + j]! = 1 then result + ((2 ^ j : ℕ) : KB) else result) 0

/-- Two different inputs of `f` with the same output. -/
def Collision {α β : Type} (f : α → β) (x y : α) : Prop :=
  x ≠ y ∧ f x = f y

private theorem foldl_reduce31 (vals : List KB) (result power : Fr) :
    (vals.foldl (fun (acc : Fr × Fr) val => (acc.1 + (val.val : Fr) * acc.2, acc.2 * 2 ^ 31))
      (result, power)).1 = result + power * reduce31 vals := by
  induction vals generalizing result power with
  | nil => simp [reduce31]
  | cons a l ih =>
    rw [List.foldl_cons, ih, reduce31]
    ring

theorem reduce31Circuit_eq (vals : List KB) : reduce31Circuit vals = reduce31 vals := by
  rw [reduce31Circuit, foldl_reduce31, zero_add, one_mul]

private theorem reduce31_eq_cast (l : List KB) :
    reduce31 l = ((Nat.ofDigits (2 ^ 31) (l.map ZMod.val) : ℕ) : Fr) := by
  induction l with
  | nil => simp [reduce31]
  | cons a l ih =>
    rw [reduce31, ih, List.map_cons, Nat.ofDigits_cons]
    push_cast
    ring

private theorem val_lt_base {l : List KB} : ∀ x ∈ l.map ZMod.val, x < 2 ^ 31 := by
  intro x hx
  obtain ⟨a, -, rfl⟩ := List.mem_map.mp hx
  exact (ZMod.val_lt a).trans KoalaBear.p_lt

private theorem ofDigits_lt {l : List KB} (h : l.length ≤ 8) :
    Nat.ofDigits (2 ^ 31) (l.map ZMod.val) < 2 ^ 248 :=
  calc Nat.ofDigits (2 ^ 31) (l.map ZMod.val)
      < (2 ^ 31) ^ (l.map ZMod.val).length :=
        Nat.ofDigits_lt_base_pow_length (by norm_num) val_lt_base
    _ ≤ (2 ^ 31) ^ 8 := Nat.pow_le_pow_right (by norm_num) (by simpa using h)
    _ = 2 ^ 248 := by norm_num

/-- On at most 8 elements `reduce31` is the integer `Σ valᵢ * 2^(31 i)`: it does not wrap. -/
theorem reduce31_val {l : List KB} (h : l.length ≤ 8) :
    (reduce31 l).val = Nat.ofDigits (2 ^ 31) (l.map ZMod.val) := by
  rw [reduce31_eq_cast, ZMod.val_cast_of_lt]
  have := ofDigits_lt h
  have := Bls12381.r_gt
  omega

theorem reduce31_val_lt {l : List KB} (h : l.length ≤ 8) : (reduce31 l).val < 2 ^ 248 :=
  reduce31_val h ▸ ofDigits_lt h

theorem reduce31_injective {l₁ l₂ : List KB} (hlen : l₁.length = l₂.length) (h : l₁.length ≤ 8)
    (heq : reduce31 l₁ = reduce31 l₂) : l₁ = l₂ := by
  have hval := congrArg ZMod.val heq
  rw [reduce31_val h, reduce31_val (hlen ▸ h)] at hval
  exact List.map_injective_iff.mpr (ZMod.val_injective _)
    (Nat.ofDigits_inj_of_len_eq (by norm_num) (by simpa using hlen) val_lt_base val_lt_base hval)

theorem bits_getElem (x : ℕ) {n k : ℕ} (hk : k < n) :
    (bits x n)[k]'(by simpa using hk) = ((x / 2 ^ k % 2 : ℕ) : Fr) := by
  induction n generalizing x k with
  | zero => omega
  | succ n ih =>
    cases k with
    | zero => simp [bits]
    | succ k =>
      simp only [bits, List.getElem_cons_succ]
      rw [ih (x / 2) (by omega), Nat.div_div_eq_div_mul, ← pow_succ']

private theorem foldl_bits (x m : ℕ) :
    (List.range m).foldl (fun (result : KB) j =>
      if ((x / 2 ^ j % 2 : ℕ) : Fr) = 1 then result + ((2 ^ j : ℕ) : KB) else result) 0 =
      ((x % 2 ^ m : ℕ) : KB) := by
  induction m with
  | zero => simp [Nat.mod_one]
  | succ m ih =>
    rw [List.range_succ, List.foldl_append, ih, List.foldl_cons, List.foldl_nil, Nat.mod_pow_succ]
    rcases Nat.mod_two_eq_zero_or_one (x / 2 ^ m) with h | h <;> simp [h]

theorem split32Circuit_eq (v : Fr) {n : ℕ} (hn : n ≤ 4) : split32Circuit v n = split32 v n := by
  refine List.map_congr_left fun i hi => ?_
  have hi : i < 4 := (List.mem_range.mp hi).trans_le hn
  rw [← foldl_bits]
  refine List.foldl_ext _ _ _ fun result j hj => ?_
  have hj : j < 64 := List.mem_range.mp hj
  rw [getElem!_pos _ _ (by simp; omega), bits_getElem _ (by omega), Nat.div_div_eq_div_mul,
    ← pow_add, Nat.mul_comm i]

/-- `split32` is not injective: it keeps each 64-bit digit only modulo the KoalaBear prime. -/
theorem split32_collision : Collision (fun v => split32 v 4) (KoalaBear.p : Fr) 0 := by
  have hlt := KoalaBear.p_lt
  have hval : (KoalaBear.p : Fr).val = KoalaBear.p :=
    ZMod.val_cast_of_lt (by have := Bls12381.r_gt; omega)
  refine ⟨fun h => KoalaBear.p_prime.ne_zero (by rw [← hval, h, ZMod.val_zero]),
    List.map_congr_left fun i _ => ?_⟩
  rw [hval, ZMod.val_zero, Nat.zero_div, Nat.zero_mod, Nat.cast_zero]
  rcases Nat.eq_zero_or_pos i with rfl | hi
  · rw [Nat.mul_zero, pow_zero, Nat.div_one, Nat.mod_eq_of_lt (by omega), ZMod.natCast_self]
  · rw [Nat.div_eq_of_lt (hlt.trans_le (Nat.pow_le_pow_right (by norm_num) (by omega))),
      Nat.zero_mod, Nat.cast_zero]

end SP1Wrap.Outer
