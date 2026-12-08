import SP1Wrap.Circuit.Define
import SP1Wrap.Dsl.Decode
import Lean.Data.Json

/-!
Runs the Lean model of `Circuit.Define` on a real `constraints.json` and gnark witness with honest
hints. By `SP1Wrap.define_run_sound`, acceptance means the constraint program accepts the witness.
-/

open SP1Wrap Lean

def fail {α : Type} (msg : String) : IO α := throw (IO.userError msg)

def readJson (path : String) : IO Json := do
  match Json.parse (← IO.FS.readFile path) with
  | .ok json => pure json
  | .error e => fail s!"{path}: {e}"

def field (json : Json) (key : String) : IO Json :=
  match json.getObjVal? key with
  | .ok v => pure v
  | .error e => fail e

def strings (json : Json) : IO (Array String) :=
  match json.getArr? >>= (·.mapM (·.getStr?)) with
  | .ok v => pure v
  | .error e => fail e

def nat (s : String) : IO Nat :=
  match parseNat s with
  | some n => pure n
  | none => fail s!"{s} is not a canonical natural number"

def readOps (path : String) : IO (List Op) := do
  let .ok constraints := (← readJson path).getArr? | fail s!"{path}: array expected"
  let ops ← constraints.mapM fun c => do
    let .ok opcode := (← field c "opcode").getStr? | fail "opcode: string expected"
    let .ok args := (← field c "args").getArr? | fail "args: array expected"
    match Op.decode opcode (← args.mapM strings) with
    | .ok op => pure op
    | .error e => fail e
  pure ops.toList

def readAssignment (path : String) : IO Assignment := do
  let json ← readJson path
  let scalar (key : String) : IO Fr := do
    let .ok s := (← field json key).getStr? | fail s!"{key}: string expected"
    pure ((← nat s) : Fr)
  let frs (key : String) : IO (Array Fr) := do
    (← strings (← field json key)).mapM fun s => do pure ((← nat s) : Fr)
  let .ok exts := (← field json "exts").getArr? | fail "exts: array expected"
  let exts ← exts.mapM fun e => do
    let c : Array Nat ← (← strings e).mapM nat
    let coeff (i : Nat) : IO Fr :=
      match c[i]? with
      | some x => pure (x : Fr)
      | none => fail "exts: 4 coefficients expected"
    pure (← coeff 0, ← coeff 1, ← coeff 2, ← coeff 3)
  pure {
    vkeyHash := ← scalar "vkey_hash"
    committedValuesDigest := ← scalar "committed_values_digest"
    exitCode := ← scalar "exit_code"
    vkRoot := ← scalar "vk_root"
    proofNonce := ← scalar "proof_nonce"
    vars := ← frs "vars"
    felts := ← frs "felts"
    exts }

/-- Index and message of the first constraint that the honest run does not satisfy. -/
def firstFailure (g : Bool) (w : Assignment) (ops : List Op) : Option (Nat × String) := Id.run do
  let mut s : State := {}
  let mut i := 0
  for op in ops do
    match (step g w s op).run with
    | .ok s' => s := s'
    | .error e => return some (i, e)
    i := i + 1
  return none

def main (args : List String) : IO UInt32 := do
  let (g, paths) := match args with
    | "--groth16" :: rest => (true, rest)
    | rest => (false, rest)
  let [constraints, witness] := paths
    | fail "usage: check-circuit [--groth16] <constraints.json> <witness.json>"
  let ops ← readOps constraints
  let w ← readAssignment witness
  IO.println s!"{ops.length} constraints, {w.vars.size} vars, {w.felts.size} felts, \
    {w.exts.size} exts"
  unless ops.all fun op => decide op.WellFormed do
    IO.println "rejected: a constant is not canonical"
    return 1
  match (define g w ops).run with
  | .ok () =>
    IO.println "accepted"
    return 0
  | .error e =>
    match (rangeCheckWitness g w).run, firstFailure g w ops with
    | .ok (), some (i, e) => IO.println s!"rejected at constraint {i}: {e}"
    | _, _ => IO.println s!"rejected in the witness range checks: {e}"
    return 1
