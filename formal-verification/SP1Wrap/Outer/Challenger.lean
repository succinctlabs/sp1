import SP1Wrap.Outer.Hash

/-!
Models the Fiat-Shamir challenger of the outer configuration as two state machines: the native
`MultiField32Challenger` (Plonky3 `p3-challenger/src/multi_field_challenger.rs`), which splits
both squeezed field elements at once, and the circuit `MultiField32ChallengerVariable`
(`crates/recursion/circuit/src/challenger.rs`), which splits each one when it is first needed.
Where the Rust panics on an empty buffer, the model returns 0. Assertions are not modelled.

Proves that from the initial states both return the same values on every sequence of operations,
and that two different commitments can be observed in the same way.
-/

namespace SP1Wrap.Outer

/-- State of the native `MultiField32Challenger`. -/
structure NativeChallenger where
  spongeState : State
  inputBuffer : List KB
  outputBuffer : List KB

/-- State of the circuit `MultiField32ChallengerVariable`. -/
structure CircuitChallenger where
  spongeState : State
  inputBuffer : List KB
  outputBuffer : List KB
  outputVarBuffer : List Fr

inductive ChallengerOp where
  | observe (value : KB)
  | observeCommitment (value : Fr)
  | sample
  | sampleBits (n : ℕ)

/-- What a sampling operation returns. The native bit sample `x` is recorded as `bits x n`. -/
inductive ChallengerOutput where
  | felt (x : KB)
  | bits (bs : List Fr)

variable (perm : State → State)

namespace NativeChallenger

def init : NativeChallenger := ⟨(0, 0, 0), [], []⟩

def duplexing (c : NativeChallenger) : NativeChallenger :=
  let state := perm (overwrite c.spongeState ((chunks 8 c.inputBuffer).map reduce31))
  ⟨state, [], split32 state.1 4 ++ split32 state.2.1 4⟩

def observe (c : NativeChallenger) (value : KB) : NativeChallenger :=
  let c := { c with inputBuffer := c.inputBuffer ++ [value], outputBuffer := [] }
  if c.inputBuffer.length = 16 then c.duplexing perm else c

def observeCommitment (c : NativeChallenger) (value : Fr) : NativeChallenger :=
  (split32 value 4).foldl (observe perm) c

def sample (c : NativeChallenger) : KB × NativeChallenger :=
  let c := if c.inputBuffer ≠ [] ∨ c.outputBuffer = [] then c.duplexing perm else c
  (c.outputBuffer.getLastD 0, { c with outputBuffer := c.outputBuffer.dropLast })

/-- Returns the integer `rand_usize & ((1 << n) - 1)`. -/
def sampleBits (c : NativeChallenger) (n : ℕ) : ℕ × NativeChallenger :=
  let (x, c) := c.sample perm
  (x.val % 2 ^ n, c)

def run : NativeChallenger → List ChallengerOp → List ChallengerOutput
  | _, [] => []
  | c, .observe value :: ops => run (c.observe perm value) ops
  | c, .observeCommitment value :: ops => run (c.observeCommitment perm value) ops
  | c, .sample :: ops => .felt (c.sample perm).1 :: run (c.sample perm).2 ops
  | c, .sampleBits n :: ops =>
    .bits (bits (c.sampleBits perm n).1 n) :: run (c.sampleBits perm n).2 ops

end NativeChallenger

namespace CircuitChallenger

def init : CircuitChallenger := ⟨(0, 0, 0), [], [], []⟩

def duplexing (c : CircuitChallenger) : CircuitChallenger :=
  let state := perm (overwrite c.spongeState ((chunks 8 c.inputBuffer).map reduce31Circuit))
  ⟨state, [], [], [state.1, state.2.1]⟩

def splitVar (c : CircuitChallenger) : CircuitChallenger :=
  { c with
    outputBuffer := c.outputBuffer ++ split32Circuit (c.outputVarBuffer.getLastD 0) 4
    outputVarBuffer := c.outputVarBuffer.dropLast }

def observe (c : CircuitChallenger) (value : KB) : CircuitChallenger :=
  let c := { c with inputBuffer := c.inputBuffer ++ [value], outputBuffer := [],
                    outputVarBuffer := [] }
  if c.inputBuffer.length = 16 then c.duplexing perm else c

def observeCommitment (c : CircuitChallenger) (value : Fr) : CircuitChallenger :=
  (split32Circuit value 4).foldl (observe perm) c

def sample (c : CircuitChallenger) : KB × CircuitChallenger :=
  let c :=
    if c.inputBuffer ≠ [] ∨ (c.outputBuffer = [] ∧ c.outputVarBuffer = []) then c.duplexing perm
    else c
  let c := if c.outputBuffer = [] then c.splitVar else c
  (c.outputBuffer.getLastD 0, { c with outputBuffer := c.outputBuffer.dropLast })

def sampleBits (c : CircuitChallenger) (n : ℕ) : List Fr × CircuitChallenger :=
  let (x, c) := c.sample perm
  ((bits x.val 31).take n, c)

def run : CircuitChallenger → List ChallengerOp → List ChallengerOutput
  | _, [] => []
  | c, .observe value :: ops => run (c.observe perm value) ops
  | c, .observeCommitment value :: ops => run (c.observeCommitment perm value) ops
  | c, .sample :: ops => .felt (c.sample perm).1 :: run (c.sample perm).2 ops
  | c, .sampleBits n :: ops => .bits (c.sampleBits perm n).1 :: run (c.sampleBits perm n).2 ops

end CircuitChallenger

/-- The native output buffer is what the circuit has yet to split, then what it has split. -/
private def Sim (n : NativeChallenger) (c : CircuitChallenger) : Prop :=
  n.spongeState = c.spongeState ∧ n.inputBuffer = c.inputBuffer ∧
    n.outputBuffer = c.outputVarBuffer.flatMap (split32 · 4) ++ c.outputBuffer

private theorem split32_ne_nil (v : Fr) : split32 v 4 ≠ [] := by
  simp [split32]

private theorem Sim.duplexing {n : NativeChallenger} {c : CircuitChallenger} (h : Sim n c) :
    Sim (n.duplexing perm) (c.duplexing perm) := by
  simp [Sim, NativeChallenger.duplexing, CircuitChallenger.duplexing, h.1, h.2.1,
    funext reduce31Circuit_eq]

private theorem Sim.observe {n : NativeChallenger} {c : CircuitChallenger} (h : Sim n c)
    (value : KB) : Sim (n.observe perm value) (c.observe perm value) := by
  have h' : Sim { n with inputBuffer := c.inputBuffer ++ [value], outputBuffer := [] }
      { c with inputBuffer := c.inputBuffer ++ [value], outputBuffer := [],
               outputVarBuffer := [] } := ⟨h.1, rfl, rfl⟩
  unfold NativeChallenger.observe CircuitChallenger.observe
  simp only [h.2.1]
  split
  · exact h'.duplexing perm
  · exact h'

private theorem Sim.observeCommitment {n : NativeChallenger} {c : CircuitChallenger}
    (h : Sim n c) (value : Fr) :
    Sim (n.observeCommitment perm value) (c.observeCommitment perm value) := by
  unfold NativeChallenger.observeCommitment CircuitChallenger.observeCommitment
  rw [split32Circuit_eq value le_rfl]
  induction split32 value 4 generalizing n c with
  | nil => exact h
  | cons x l ih => exact ih (h.observe perm x)

private theorem Sim.pop {n : NativeChallenger} {c : CircuitChallenger} (h : Sim n c)
    (hc : c.outputBuffer ≠ []) :
    n.outputBuffer.getLastD 0 = c.outputBuffer.getLastD 0 ∧
      Sim { n with outputBuffer := n.outputBuffer.dropLast }
        { c with outputBuffer := c.outputBuffer.dropLast } := by
  obtain ⟨init, last, hlast⟩ := (List.eq_nil_or_concat' c.outputBuffer).resolve_left hc
  refine ⟨?_, h.1, h.2.1, ?_⟩
  · rw [h.2.2, hlast, ← List.append_assoc, List.getLastD_concat, List.getLastD_concat]
  · simp only [h.2.2, hlast, ← List.append_assoc, List.dropLast_concat]

private theorem Sim.splitVar {n : NativeChallenger} {c : CircuitChallenger} (h : Sim n c)
    (hne : c.outputBuffer ≠ [] ∨ c.outputVarBuffer ≠ []) :
    Sim n (if c.outputBuffer = [] then c.splitVar else c) ∧
      (if c.outputBuffer = [] then c.splitVar else c).outputBuffer ≠ [] := by
  split
  · next hc =>
    obtain ⟨init, last, hlast⟩ :=
      (List.eq_nil_or_concat' c.outputVarBuffer).resolve_left (hne.resolve_left (not_not.mpr hc))
    have hsplit : c.splitVar.outputBuffer = split32 last 4 := by
      simp [CircuitChallenger.splitVar, hc, hlast, split32Circuit_eq]
    refine ⟨⟨h.1, h.2.1, ?_⟩, hsplit ▸ split32_ne_nil last⟩
    rw [hsplit, h.2.2, hc, hlast]
    simp [CircuitChallenger.splitVar, hlast]
  · next hc => exact ⟨h, hc⟩

private theorem Sim.sample {n : NativeChallenger} {c : CircuitChallenger} (h : Sim n c) :
    (n.sample perm).1 = (c.sample perm).1 ∧ Sim (n.sample perm).2 (c.sample perm).2 := by
  have hnil : c.outputVarBuffer.flatMap (split32 · 4) = [] ↔ c.outputVarBuffer = [] := by
    cases c.outputVarBuffer <;> simp [split32_ne_nil]
  have hcond : (n.inputBuffer ≠ [] ∨ n.outputBuffer = []) ↔
      (c.inputBuffer ≠ [] ∨ (c.outputBuffer = [] ∧ c.outputVarBuffer = [])) := by
    rw [h.2.1, h.2.2, List.append_eq_nil_iff, hnil, and_comm]
  unfold NativeChallenger.sample CircuitChallenger.sample
  by_cases hd : c.inputBuffer ≠ [] ∨ (c.outputBuffer = [] ∧ c.outputVarBuffer = [])
  · simp only [ite_eq_left hd, ite_eq_left (hcond.mpr hd)]
    obtain ⟨h', hne⟩ := (h.duplexing perm).splitVar (.inr (by simp [CircuitChallenger.duplexing]))
    exact h'.pop hne
  · simp only [ite_eq_right hd, ite_eq_right (hcond.not.mpr hd)]
    obtain ⟨h', hne⟩ := h.splitVar (by tauto)
    exact h'.pop hne

private theorem take_bits (x : ℕ) {n m : ℕ} (h : n ≤ m) :
    (bits x m).take n = bits (x % 2 ^ n) n := by
  induction n generalizing x m with
  | zero => simp [bits]
  | succ n ih =>
    obtain ⟨m, rfl⟩ : ∃ k, m = k + 1 := ⟨m - 1, by omega⟩
    simp only [bits, List.take_succ_cons]
    rw [ih (x / 2) (by omega), Nat.mod_mod_of_dvd x (dvd_pow_self 2 n.succ_ne_zero), pow_succ',
      Nat.mod_mul_right_div_self]

private theorem Sim.run {n : NativeChallenger} {c : CircuitChallenger} (h : Sim n c)
    (ops : List ChallengerOp) (hbits : ∀ k, .sampleBits k ∈ ops → k ≤ 31) :
    n.run perm ops = c.run perm ops := by
  induction ops generalizing n c with
  | nil => rfl
  | cons op ops ih =>
    have hbits' : ∀ k, .sampleBits k ∈ ops → k ≤ 31 := fun k hk =>
      hbits k (List.mem_cons_of_mem _ hk)
    cases op with
    | observe value => exact ih (h.observe perm value) hbits'
    | observeCommitment value => exact ih (h.observeCommitment perm value) hbits'
    | sample =>
      obtain ⟨hx, h'⟩ := h.sample perm
      simp only [NativeChallenger.run, CircuitChallenger.run, hx, ih h' hbits']
    | sampleBits k =>
      obtain ⟨hx, h'⟩ := h.sample perm
      simp only [NativeChallenger.run, CircuitChallenger.run, NativeChallenger.sampleBits,
        CircuitChallenger.sampleBits, hx, ih h' hbits',
        take_bits _ (hbits k List.mem_cons_self)]

/-- The native verifier and the circuit derive the same challenges. -/
theorem challenger_run_eq (ops : List ChallengerOp) (hbits : ∀ n, .sampleBits n ∈ ops → n ≤ 31) :
    NativeChallenger.init.run perm ops = CircuitChallenger.init.run perm ops :=
  Sim.run perm ⟨rfl, rfl, rfl⟩ ops hbits

/-- The challenger sees a commitment only through `split32`, so it does not bind it. -/
theorem CircuitChallenger.observeCommitment_collision (c : CircuitChallenger) :
    Collision (c.observeCommitment perm) (KoalaBear.p : Fr) 0 := by
  refine ⟨split32_collision.1, ?_⟩
  unfold CircuitChallenger.observeCommitment
  rw [split32Circuit_eq _ le_rfl, split32Circuit_eq _ le_rfl,
    show split32 (KoalaBear.p : Fr) 4 = split32 0 4 from split32_collision.2]

end SP1Wrap.Outer
