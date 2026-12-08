import SP1Wrap.Field.Prime
import Mathlib.Tactic

/-! Binary digits as field elements, the form in which the circuit handles them. -/

namespace SP1Wrap

/-- The `n` low binary digits of `x`, least significant first. -/
def bits (x : ℕ) : ℕ → List Fr
  | 0 => []
  | n + 1 => ((x % 2 : ℕ) : Fr) :: bits (x / 2) n

@[simp] theorem bits_length (x n : ℕ) : (bits x n).length = n := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih => simp [bits, ih]

theorem bits_zero (k : ℕ) : bits 0 k = List.replicate k 0 := by
  induction k with
  | zero => rfl
  | succ k ih => simp [bits, List.replicate_succ, ih]

theorem bits_append_zero {x n : ℕ} (hx : x < 2 ^ n) (k : ℕ) :
    bits x n ++ List.replicate k 0 = bits x (n + k) := by
  induction n generalizing x with
  | zero =>
    have hx0 : x = 0 := by simpa using hx
    simp [hx0, bits, bits_zero]
  | succ n ih =>
    have : x / 2 < 2 ^ n := by
      rw [pow_succ] at hx
      omega
    simp [bits, Nat.succ_add, ← ih this]

end SP1Wrap
