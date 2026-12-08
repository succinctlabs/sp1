import SP1Wrap.Circuit.Poseidon2Constants

/-!
Poseidon2 over the BLS12-381 scalar field with width 3, transcribed from
`crates/recursion/gnark-ffi/go/sp1/poseidon2/{poseidon2,utils}.go`. The chip only adds and
multiplies, so under an assignment it is this function.
-/

namespace SP1Wrap.Poseidon2Bls

open Poseidon2

abbrev State3 := Fr × Fr × Fr

def matrixPermute : State3 → State3
  | (s0, s1, s2) =>
    let sum := s0 + s1 + s2
    (s0 + sum, s1 + sum, s2 + sum)

def diffusionPermute : State3 → State3
  | (s0, s1, s2) =>
    let sum := 0 + s0 + s1 + s2
    (s0 * 1 + sum, s1 * 1 + sum, s2 * 2 + sum)

def sboxP (x : Fr) : Fr :=
  let squared := x * x
  let input4 := squared * squared
  input4 * x

def externalRound (s : State3) (rc : State3) : State3 :=
  matrixPermute (sboxP (s.1 + rc.1), sboxP (s.2.1 + rc.2.1), sboxP (s.2.2 + rc.2.2))

def internalRound (s : State3) (rc : State3) : State3 :=
  diffusionPermute (sboxP (s.1 + rc.1), s.2.1, s.2.2)

/-- `Poseidon2Chip.PermuteMut`: 4 external rounds, 56 internal rounds, 4 external rounds. -/
def permute (s : State3) : State3 :=
  let s := matrixPermute s
  let s := (rc3.take 4).foldl externalRound s
  let s := ((rc3.drop 4).take 56).foldl internalRound s
  (rc3.drop 60).foldl externalRound s

end SP1Wrap.Poseidon2Bls
