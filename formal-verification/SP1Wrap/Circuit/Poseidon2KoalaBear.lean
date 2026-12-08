import SP1Wrap.Circuit.KoalaBearChip
import SP1Wrap.Circuit.Poseidon2Constants

/-!
Poseidon2 over KoalaBear with width 16 on the KoalaBear chip, transcribed from
`crates/recursion/gnark-ffi/go/sp1/poseidon2/poseidon2_koalabear.go`.
-/

namespace SP1Wrap.Poseidon2KoalaBear

open Chip Poseidon2

def addRc (g : Bool) (state : List Variable) (rc : List ℕ) : Circ Fr (List Variable) :=
  (state.zip rc).mapM fun sc => addF g sc.1 (newFConst sc.2)

def sboxPKb (g : Bool) (input : Variable) : Circ Fr Variable := do
  let inputCpy ← addF g input (newFConst 0)
  let inputCpy ← reduceSlow g inputCpy
  let i2 := inputCpy.value * inputCpy.value
  let i3 := inputCpy.value * i2
  reduceSlow g ⟨i3, KoalaBear.p ^ 3⟩

def mdsLight4 (g : Bool) (s0 s1 s2 s3 : Variable) :
    Circ Fr (Variable × Variable × Variable × Variable) := do
  let t01 ← addF g s0 s1
  let t23 ← addF g s2 s3
  let t0123 ← addF g t01 t23
  let t01123 ← addF g t0123 s1
  let t01233 ← addF g t0123 s3
  let n3 ← addF g t01233 (← mulFConst g s0 2)
  let n1 ← addF g t01123 (← mulFConst g s2 2)
  let n0 ← addF g t01123 t01
  let n2 ← addF g t01233 t23
  pure (n0, n1, n2, n3)

def mdsBlocks (g : Bool) : List Variable → Circ Fr (List Variable)
  | s0 :: s1 :: s2 :: s3 :: rest => do
    let (n0, n1, n2, n3) ← mdsLight4 g s0 s1 s2 s3
    let rest ← mdsBlocks g rest
    pure (n0 :: n1 :: n2 :: n3 :: rest)
  | _ => pure []

def blockSums (g : Bool) (sums : List Variable) : List Variable → Circ Fr (List Variable)
  | s0 :: s1 :: s2 :: s3 :: rest => do
    let sums ← (sums.zip [s0, s1, s2, s3]).mapM fun x => addF g x.1 x.2
    blockSums g sums rest
  | _ => pure sums

def addSums (g : Bool) (sums : List Variable) : List Variable → Circ Fr (List Variable)
  | s0 :: s1 :: s2 :: s3 :: rest => do
    let block ← ([s0, s1, s2, s3].zip sums).mapM fun x => addF g x.1 x.2
    let rest ← addSums g sums rest
    pure (block ++ rest)
  | _ => pure []

/-- `externalLinearLayer`: the 4x4 matrix on each block, then every block gets the block sum. -/
def externalLinearLayer (g : Bool) (state : List Variable) : Circ Fr (List Variable) := do
  let state ← mdsBlocks g state
  let sums ← blockSums g (state.take 4) (state.drop 4)
  addSums g sums state

def matInternalDiagM1 : List ℕ :=
  [2130706431, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 32768]

def montyInverse : ℕ := 1057030144

/-- `diffusionPermuteMut`, with `matmulInternal` inlined. -/
def diffusionPermuteKb (g : Bool) (state : List Variable) : Circ Fr (List Variable) := do
  let sum ← state.foldlM (addF g) (newFConst 0)
  let state ← (state.zip matInternalDiagM1).mapM fun sd => do
    let scaled ← mulF g sd.1 (newFConst sd.2)
    addF g scaled sum
  state.mapM fun s => mulF g s (newFConst montyInverse)

def externalRoundKb (g : Bool) (state : List Variable) (rc : List ℕ) :
    Circ Fr (List Variable) := do
  let state ← addRc g state rc
  let state ← state.mapM (sboxPKb g)
  externalLinearLayer g state

def internalRoundKb (g : Bool) : List Variable → List ℕ → Circ Fr (List Variable)
  | s0 :: rest, c0 :: _ => do
    let s0 ← addF g s0 (newFConst c0)
    let s0 ← sboxPKb g s0
    diffusionPermuteKb g (s0 :: rest)
  | _, _ => Circ.fail "PermuteKoalaBear: empty state or round constants"

/-- `Poseidon2KoalaBearChip.PermuteMut`: 4 external, 20 internal, 4 external rounds. -/
def permuteKb (g : Bool) (state : List Variable) : Circ Fr (List Variable) := do
  let state ← externalLinearLayer g state
  let state ← (rc16.take 4).foldlM (externalRoundKb g) state
  let state ← ((rc16.drop 4).take 20).foldlM (internalRoundKb g) state
  (rc16.drop 24).foldlM (externalRoundKb g) state

end SP1Wrap.Poseidon2KoalaBear
