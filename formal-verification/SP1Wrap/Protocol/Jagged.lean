import Mathlib.Tactic

/-!
Models `BranchingProgram::eval` (`slop/crates/jagged/src/poly.rs`), the branching program that the
jagged polynomial commitment verifier evaluates, natively and in the recursion circuit.

Proves that `eval` has degree at most 1 in every coordinate, and that on bits it equals the
indicator `index = prefixSum + row ∧ index < nextPrefixSum` if the prefix sums have at most as many
bits as the program has layers. So `eval` is the multilinear extension of that indicator.
-/

namespace SP1Wrap.Jagged

variable {K : Type*} [CommRing K]

structure MemoryState where
  carry : Bool
  comparisonSoFar : Bool
  deriving DecidableEq

def MemoryState.success : MemoryState := ⟨false, true⟩

def MemoryState.initialState : MemoryState := ⟨false, false⟩

structure BitState where
  rowBit : Bool
  indexBit : Bool
  currColPrefixSumBit : Bool
  nextColPrefixSumBit : Bool

def allBitStates : List BitState :=
  [false, true].flatMap fun rowBit => [false, true].flatMap fun indexBit =>
    [false, true].flatMap fun currColBit => [false, true].map fun nextColBit =>
      ⟨rowBit, indexBit, currColBit, nextColBit⟩

/-- `none` is `StateOrFail::Fail`. -/
def transitionFunction (bitState : BitState) (memoryState : MemoryState) : Option MemoryState :=
  let sum := bitState.rowBit.toNat + memoryState.carry.toNat + bitState.currColPrefixSumBit.toNat
  if bitState.indexBit.toNat ≠ sum &&& 1 then none
  else some ⟨sum >>> 1 ≠ 0,
    if bitState.indexBit = bitState.nextColPrefixSumBit then memoryState.comparisonSoFar
    else bitState.nextColPrefixSumBit⟩

/-- `partial_lagrange`: the weight of each bit string, first coordinate most significant. -/
def partialLagrange (point : List K) : List K :=
  point.foldl (fun evals x => evals.flatMap fun v => [v - v * x, v * x]) [1]

/-- `get_ith_least_significant_val`: coordinate `i` from the end, and zero past the start. -/
def leastSignificantVal (point : List K) (i : ℕ) : K := point.reverse.getD i 0

/-- One layer of `eval`: the new `state_by_state_results` at `memoryState`. -/
def layer (point : List K) (results : MemoryState → K) (memoryState : MemoryState) : K :=
  (((partialLagrange point).zip allBitStates).map fun (elem, bitState) =>
    elem * (transitionFunction bitState memoryState).elim 0 results).sum

/-- `BranchingProgram::eval`, with the two points of `BranchingProgram::new` as arguments. -/
def eval (zRow zIndex prefixSum nextPrefixSum : List K) : K :=
  (List.range (max zIndex.length zRow.length + 1)).foldr
    (fun i => layer [leastSignificantVal zRow i, leastSignificantVal zIndex i,
      leastSignificantVal prefixSum i, leastSignificantVal nextPrefixSum i])
    (fun m => if m = .success then 1 else 0) .initialState

/-- The number with big-endian binary digits `bits`. -/
def value (bits : List Bool) : ℕ := bits.foldl (fun n b => 2 * n + b.toNat) 0

/-- The point whose coordinates are `bits`. -/
def toPoint (bits : List Bool) : List K := bits.map fun b => if b then 1 else 0

/-- `f` has degree at most 1 in each coordinate. -/
def Multilinear (f : List K → K) : Prop :=
  ∀ z₁ x z₂, f (z₁ ++ x :: z₂) = (1 - x) * f (z₁ ++ 0 :: z₂) + x * f (z₁ ++ 1 :: z₂)

/-- `eval` with `n` layers, where layer `i` reads `point i`. -/
private def run (point : ℕ → List K) (n : ℕ) : MemoryState → K :=
  (List.range n).foldr (fun i => layer (point i)) fun m => if m = .success then 1 else 0

private theorem run_succ (point : ℕ → List K) (n : ℕ) :
    run point (n + 1) = layer (point 0) (run (fun i => point (i + 1)) n) := by
  simp [run, List.range_succ_eq_map, List.foldr_map]

private theorem layer_toPoint (a b c d : Bool) (results : MemoryState → K) (m : MemoryState) :
    layer (toPoint [a, b, c, d]) results m =
      (transitionFunction ⟨a, b, c, d⟩ m).elim 0 results := by
  cases a <;> cases b <;> cases c <;> cases d <;>
    simp [layer, toPoint, partialLagrange, allBitStates]

/-- The program accepts from `m` when its remaining layers read these numbers. -/
private abbrev Accepts (m : MemoryState) (row index prefixSum nextPrefixSum : ℕ) : Prop :=
  index = prefixSum + row + m.carry.toNat ∧
    (index < nextPrefixSum ∨ index = nextPrefixSum ∧ m.comparisonSoFar)

private theorem transition_accepts (a b c d : Bool) (m : MemoryState) (r i p t : ℕ) :
    (transitionFunction ⟨a, b, c, d⟩ m).elim False (Accepts · r i p t) ↔
      Accepts m (2 * r + a.toNat) (2 * i + b.toNat) (2 * p + c.toNat) (2 * t + d.toNat) := by
  cases a <;> cases b <;> cases c <;> cases d <;> rcases m with ⟨_ | _, _ | _⟩ <;>
    simp [transitionFunction, Accepts] <;> omega

private theorem run_bits (r i p t n : ℕ) (m : MemoryState) :
    run (fun k => toPoint [r.testBit k, i.testBit k, p.testBit k, t.testBit k]) n m =
      if Accepts m (r % 2 ^ n) (i % 2 ^ n) (p % 2 ^ n) (t % 2 ^ n) then (1 : K) else 0 := by
  induction n generalizing r i p t m with
  | zero => rcases m with ⟨_ | _, _ | _⟩ <;> simp [run, MemoryState.success, Nat.mod_one]
  | succ n ih =>
    have hmod (x : ℕ) : x % 2 ^ (n + 1) = 2 * (x / 2 % 2 ^ n) + (x.testBit 0).toNat := by
      rw [pow_succ', Nat.mod_mul, Nat.toNat_testBit, pow_zero, Nat.div_one, add_comm]
    rw [run_succ, layer_toPoint]
    simp only [Nat.testBit_add_one, hmod, funext (ih _ _ _ _)]
    have key := transition_accepts (r.testBit 0) (i.testBit 0) (p.testBit 0) (t.testBit 0) m
    generalize transitionFunction _ m = o at key ⊢
    cases o with
    | none => exact (ite_eq_right (key _ _ _ _).mpr).symm
    | some s => exact if_congr (key _ _ _ _) rfl rfl

private theorem testBit_value (bits : List Bool) (k : ℕ) :
    (value bits).testBit k = bits.reverse.getD k false := by
  induction bits using List.reverseRecOn generalizing k with
  | nil => simp [value]
  | append_singleton l a ih => cases k <;> simp_all [value, ← Nat.bit_val, Nat.testBit_bit_succ]

private theorem leastSignificantVal_toPoint (bits : List Bool) (k : ℕ) :
    leastSignificantVal (toPoint bits) k = if (value bits).testBit k then (1 : K) else 0 := by
  rw [testBit_value, leastSignificantVal, toPoint, ← List.map_reverse]
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map]
  cases bits.reverse[k]? <;> simp

/-- The program has `max index.length row.length + 1` layers and reads no higher bits. -/
theorem eval_bits (row index prefixSum nextPrefixSum : List Bool)
    (h : prefixSum.length ≤ max index.length row.length + 1)
    (h' : nextPrefixSum.length ≤ max index.length row.length + 1) :
    eval (toPoint row) (toPoint index) (toPoint prefixSum) (toPoint nextPrefixSum) =
      if value index = value prefixSum + value row ∧ value index < value nextPrefixSum
      then (1 : K) else 0 := by
  have hmod {bits : List Bool} (hb : bits.length ≤ max index.length row.length + 1) :
      value bits % 2 ^ (max index.length row.length + 1) = value bits :=
    Nat.mod_eq_of_lt <| (Nat.lt_pow_two_of_testBit _ fun k hk => by
      simp [testBit_value, List.getD_eq_getElem?_getD, hk]).trans_le
        (Nat.pow_le_pow_right two_pos hb)
  simp only [eval, leastSignificantVal_toPoint]
  simp only [toPoint, List.length_map]
  refine (run_bits (value row) (value index) (value prefixSum) (value nextPrefixSum) _ _).trans ?_
  rw [hmod h, hmod h', hmod (by omega), hmod (by omega)]
  simp [MemoryState.initialState, Accepts]

private theorem layer_linear (point : List K) (a b : K) (f g : MemoryState → K) (m : MemoryState) :
    layer point (fun s => a * f s + b * g s) m = a * layer point f m + b * layer point g m := by
  simp only [layer]
  induction (partialLagrange point).zip allBitStates with
  | nil => simp
  | cons e l ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    cases transitionFunction e.2 m <;> simp
    ring

private theorem run_affine {x : K} {k : ℕ} {pt pt₀ pt₁ : ℕ → List K}
    (hne : ∀ i, i ≠ k → pt₀ i = pt i ∧ pt₁ i = pt i)
    (hk : ∀ res m, layer (pt k) res m = (1 - x) * layer (pt₀ k) res m + x * layer (pt₁ k) res m)
    (n : ℕ) (m : MemoryState) :
    run pt n m = (1 - x) * run pt₀ n m + x * run pt₁ n m := by
  induction n generalizing k pt pt₀ pt₁ m with
  | zero =>
    simp only [run, List.range_zero, List.foldr_nil]
    ring
  | succ n ih =>
    simp only [run_succ]
    cases k with
    | zero =>
      have h (i : ℕ) := hne (i + 1) (by simp)
      rw [funext fun i => (h i).1, funext fun i => (h i).2, hk]
    | succ k =>
      rw [(hne 0 (by simp)).1, (hne 0 (by simp)).2, ← layer_linear,
        funext (ih (fun i hi => hne (i + 1) (by simpa using hi)) hk)]

private theorem leastSignificantVal_append_cons (z₁ z₂ : List K) (x : K) (i : ℕ) :
    leastSignificantVal (z₁ ++ x :: z₂) i =
      if i < z₂.length then leastSignificantVal z₂ i
      else if i = z₂.length then x else leastSignificantVal z₁ (i - z₂.length - 1) := by
  simp only [leastSignificantVal, List.reverse_append, List.reverse_cons, List.append_assoc,
    List.getD_eq_getElem?_getD, List.getElem?_append, List.length_reverse,
    List.length_singleton]
  split_ifs with h₁ h₂ h₃ <;> first | rfl | omega | simp [h₃]

theorem eval_multilinear (zRow zIndex prefixSum nextPrefixSum : List K) :
    Multilinear (eval · zIndex prefixSum nextPrefixSum) ∧
      Multilinear (eval zRow · prefixSum nextPrefixSum) ∧
      Multilinear (eval zRow zIndex · nextPrefixSum) ∧
      Multilinear (eval zRow zIndex prefixSum ·) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> intro z₁ x z₂ <;>
    simp only [eval, List.length_append, List.length_cons] <;>
    exact run_affine (k := z₂.length)
      (fun i hi => by simp [leastSignificantVal_append_cons, hi])
      (fun res m => by
        simp [leastSignificantVal_append_cons, layer, partialLagrange, allBitStates]; ring) _ _

end SP1Wrap.Jagged
