import SP1Wrap.Circuit.Poseidon2Bls
import SP1Wrap.Circuit.Poseidon2KoalaBear
import SP1Wrap.Dsl.Op
import Std.Data.TreeMap

/-!
A transcription of `Circuit.Define` in `crates/recursion/gnark-ffi/go/sp1/sp1.go`: range check the
KoalaBear witnesses, then interpret the constraint program.
-/

namespace SP1Wrap

open Chip Gnark

/-- The assignment of the wires that `sp1.Circuit` declares. -/
structure Assignment where
  vkeyHash : Fr
  committedValuesDigest : Fr
  exitCode : Fr
  vkRoot : Fr
  proofNonce : Fr
  vars : Array Fr
  felts : Array Fr
  exts : Array (Fr × Fr × Fr × Fr)

def Assignment.publicInput (w : Assignment) : PublicInput → Fr
  | .vkeyHash => w.vkeyHash
  | .committedValuesDigest => w.committedValuesDigest
  | .exitCode => w.exitCode
  | .vkRoot => w.vkRoot
  | .proofNonce => w.proofNonce

/-- The maps `vars`, `felts` and `exts` of `Define`. -/
structure State where
  vars : Std.TreeMap String Fr := {}
  felts : Std.TreeMap String Variable := {}
  exts : Std.TreeMap String ExtVariable := {}

namespace State

def getV (s : State) (k : String) : Circ Fr Fr :=
  match s.vars[k]? with
  | some v => pure v
  | none => Circ.fail s!"var {k} is not defined"

def getF (s : State) (k : String) : Circ Fr Variable :=
  match s.felts[k]? with
  | some v => pure v
  | none => Circ.fail s!"felt {k} is not defined"

def getE (s : State) (k : String) : Circ Fr ExtVariable :=
  match s.exts[k]? with
  | some v => pure v
  | none => Circ.fail s!"ext {k} is not defined"

def setV : State → String → Fr → State
  | ⟨vars, felts, exts⟩, k, v => ⟨vars.insert k v, felts, exts⟩

def setF : State → String → Variable → State
  | ⟨vars, felts, exts⟩, k, v => ⟨vars, felts.insert k v, exts⟩

def setE : State → String → ExtVariable → State
  | ⟨vars, felts, exts⟩, k, v => ⟨vars, felts, exts.insert k v⟩

def setVs (s : State) : List String → List Fr → State
  | k :: ks, v :: vs => (s.setV k v).setVs ks vs
  | _, _ => s

def setFs (s : State) : List String → List Variable → State
  | k :: ks, v :: vs => (s.setF k v).setFs ks vs
  | _, _ => s

end State

/-- The constants are canonical, as `ConstraintCompiler` emits them. -/
def Op.WellFormed : Op → Prop
  | .immF _ c => c < KoalaBear.p
  | .immE _ c0 c1 c2 c3 =>
    c0 < KoalaBear.p ∧ c1 < KoalaBear.p ∧ c2 < KoalaBear.p ∧ c3 < KoalaBear.p
  | _ => True

instance (op : Op) : Decidable op.WellFormed := by
  unfold Op.WellFormed
  split <;> infer_instance

def rangeCheckWitness (g : Bool) (w : Assignment) : Circ Fr Unit := do
  w.felts.toList.forM (koalaBearRangeCheck g)
  w.exts.toList.forM fun e => do
    koalaBearRangeCheck g e.1
    koalaBearRangeCheck g e.2.1
    koalaBearRangeCheck g e.2.2.1
    koalaBearRangeCheck g e.2.2.2

/-- One iteration of the loop over the constraints; where the Go code panics, this fails. -/
def step (g : Bool) (w : Assignment) (s : State) : Op → Circ Fr State
  | .immV dst c => pure (s.setV dst c)
  | .immF dst c => pure (s.setF dst (newFConst c))
  | .immE dst c0 c1 c2 c3 => pure (s.setE dst (newEConst c0 c1 c2 c3))
  | .arithV o dst a b => do
    let x ← s.getV a
    let y ← s.getV b
    match o with
    | .add => pure (s.setV dst (x + y))
    | .sub => pure (s.setV dst (x - y))
    | .mul => pure (s.setV dst (x * y))
  | .arithF o dst a b => do
    let x ← s.getF a
    let y ← s.getF b
    let z ← match o with
      | .add => addF g x y
      | .sub => subF g x y
      | .mul => mulF g x y
      | .div => divF g x y
    pure (s.setF dst z)
  | .arithE o dst a b => do
    let x ← s.getE a
    let y ← s.getE b
    let z ← match o with
      | .add => addE g x y
      | .sub => subE g x y
      | .mul => mulE g x y
      | .div => divE g x y
    pure (s.setE dst z)
  | .arithEF o dst a b => do
    let x ← s.getE a
    let y ← s.getF b
    let z ← match o with
      | .add => addEF g x y
      | .sub => subEF g x y
      | .mul => mulEF g x y
      | .div => divEF g x y
    pure (s.setE dst z)
  | .negE dst a => do
    let x ← s.getE a
    let z ← negE g x
    pure (s.setE dst z)
  | .invE dst a => do
    let x ← s.getE a
    let z ← invE g x
    pure (s.setE dst z)
  | .num2BitsV outs x n => do
    let v ← s.getV x
    let bits ← toBinary v n
    if outs.length ≤ n then pure (s.setVs outs bits)
    else Circ.fail "Num2BitsV: more outputs than bits"
  | .num2BitsF outs x => do
    let f ← s.getF x
    let bits ← toBinaryF g f
    if outs.length ≤ 31 then pure (s.setVs outs bits)
    else Circ.fail "Num2BitsF: more outputs than bits"
  | .permute a b c => do
    let x ← s.getV a
    let y ← s.getV b
    let z ← s.getV c
    let out := Poseidon2Bls.permute (x, y, z)
    pure (((s.setV a out.1).setV b out.2.1).setV c out.2.2)
  | .permuteKoalaBear names => do
    if names.length = 16 then
      let state ← names.mapM s.getF
      let out ← Poseidon2KoalaBear.permuteKb g state
      pure (s.setFs names out)
    else Circ.fail "PermuteKoalaBear: 16 arguments expected"
  | .selectV dst cond a b => do
    let c ← s.getV cond
    let x ← s.getV a
    let y ← s.getV b
    let z ← select c x y
    pure (s.setV dst z)
  | .selectF dst cond a b => do
    let c ← s.getV cond
    let x ← s.getF a
    let y ← s.getF b
    let z ← selectF c x y
    pure (s.setF dst z)
  | .selectE dst cond a b => do
    let c ← s.getV cond
    let x ← s.getE a
    let y ← s.getE b
    let z ← selectE c x y
    pure (s.setE dst z)
  | .ext2Felt o0 o1 o2 o3 e => do
    let x ← s.getE e
    pure ((((s.setF o0 x.c0).setF o1 x.c1).setF o2 x.c2).setF o3 x.c3)
  | .assertEqV a b => do
    let x ← s.getV a
    let y ← s.getV b
    assertIsEqual x y
    pure s
  | .assertEqF a b => do
    let x ← s.getF a
    let y ← s.getF b
    let (x, y) ← assertIsEqualF g x y
    pure ((s.setF a x).setF b y)
  | .assertNeF a b => do
    let x ← s.getF a
    let y ← s.getF b
    assertNotEqualF g x y
    pure s
  | .assertEqE a b => do
    let x ← s.getE a
    let y ← s.getE b
    let (x, y) ← assertIsEqualE g x y
    pure ((s.setE a x).setE b y)
  | .printV _ => pure s
  | .printF a => do
    let x ← s.getF a
    let _ ← reduceSlow g x
    pure s
  | .printE a => do
    let x ← s.getE a
    let _ ← reduceE g x
    pure s
  | .witnessV dst i =>
    match w.vars[i]? with
    | some v => pure (s.setV dst v)
    | none => Circ.fail "WitnessV: index out of range"
  | .witnessF dst i =>
    match w.felts[i]? with
    | some v => pure (s.setF dst (newF v))
    | none => Circ.fail "WitnessF: index out of range"
  | .witnessE dst i =>
    match w.exts[i]? with
    | some e => pure (s.setE dst ⟨newF e.1, newF e.2.1, newF e.2.2.1, newF e.2.2.2⟩)
    | none => Circ.fail "WitnessE: index out of range"
  | .commit input a => do
    let element ← s.getV a
    assertIsEqual (w.publicInput input) element
    pure s
  | .felts2Ext dst a b c d => do
    let x0 ← s.getF a
    let x1 ← s.getF b
    let x2 ← s.getF c
    let x3 ← s.getF d
    pure (s.setE dst ⟨x0, x1, x2, x3⟩)
  | .felt2Var dst a => do
    let x ← s.getF a
    let x ← reduceSlow g x
    pure ((s.setF a x).setV dst x.value)
  | .reduceE a => do
    let x ← s.getE a
    let x ← reduceE g x
    pure (s.setE a x)
  | .eqEval acc bit x => do
    let b ← s.getF bit
    let b ← checkBool b
    let s := s.setF bit b
    let value ← s.getE x
    let oneMinusValue ← subE g (newEConst 1 0 0 0) value
    let mul ← selectE b.value value oneMinusValue
    let a ← s.getE acc
    let z ← mulE g a mul
    pure (s.setE acc z)

/-- `Circuit.Define` for the constraint program `ops`. -/
def define (g : Bool) (w : Assignment) (ops : List Op) : Circ Fr Unit := do
  rangeCheckWitness g w
  let _ ← ops.foldlM (step g w) {}
  pure ()

end SP1Wrap
