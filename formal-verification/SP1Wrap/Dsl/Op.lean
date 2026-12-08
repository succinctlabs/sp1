/-!
One `Op` is one entry of `constraints.json`, the program that `ConstraintCompiler` emits for the
wrap verifier. Operands are names of variables of three kinds: `V` in the BLS12-381 scalar field,
`F` in KoalaBear and `E` in its degree 4 extension.
-/

namespace SP1Wrap

inductive ArithV where
  | add | sub | mul

inductive Arith where
  | add | sub | mul | div

inductive PublicInput where
  | vkeyHash | committedValuesDigest | exitCode | vkRoot | proofNonce

inductive Op where
  | immV (dst : String) (c : Nat)
  | immF (dst : String) (c : Nat)
  | immE (dst : String) (c0 c1 c2 c3 : Nat)
  | arithV (o : ArithV) (dst a b : String)
  | arithF (o : Arith) (dst a b : String)
  | arithE (o : Arith) (dst a b : String)
  /-- `E` on the left, `F` on the right. -/
  | arithEF (o : Arith) (dst a b : String)
  | negE (dst a : String)
  | invE (dst a : String)
  | num2BitsV (outs : List String) (x : String) (n : Nat)
  | num2BitsF (outs : List String) (x : String)
  | permute (a b c : String)
  | permuteKoalaBear (state : List String)
  | selectV (dst cond a b : String)
  | selectF (dst cond a b : String)
  | selectE (dst cond a b : String)
  | ext2Felt (o0 o1 o2 o3 e : String)
  | assertEqV (a b : String)
  | assertEqF (a b : String)
  | assertNeF (a b : String)
  | assertEqE (a b : String)
  | printV (a : String)
  | printF (a : String)
  | printE (a : String)
  | witnessV (dst : String) (i : Nat)
  | witnessF (dst : String) (i : Nat)
  | witnessE (dst : String) (i : Nat)
  | commit (input : PublicInput) (a : String)
  | felts2Ext (dst a b c d : String)
  | felt2Var (dst a : String)
  | reduceE (a : String)
  | eqEval (acc bit x : String)

end SP1Wrap
