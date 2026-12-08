/-!
A gnark circuit under an assignment: a computation over field elements in which a hint is a value
the prover chooses and an assertion is a constraint. `Sat` is satisfiability of the constraints;
`run` is the honest prover.
-/

namespace SP1Wrap

inductive Circ (F : Type) (α : Type) : Type where
  | done : α → Circ F α
  | hintThen : F → (F → Circ F α) → Circ F α
  | assertThen : (c : Prop) → Decidable c → (Unit → Circ F α) → Circ F α
  | failed : String → Circ F α

namespace Circ

variable {F α β : Type}

def bind : Circ F α → (α → Circ F β) → Circ F β
  | done a, f => f a
  | hintThen h k, f => hintThen h fun v => (k v).bind f
  | assertThen c d k, f => assertThen c d fun u => (k u).bind f
  | failed m, _ => failed m

instance : Monad (Circ F) where
  pure := done
  bind := bind

/-- A wire the prover assigns freely. `honest` is the value its hint function computes. -/
def hint (honest : F) : Circ F F := hintThen honest done

def assert (c : Prop) [d : Decidable c] : Circ F Unit := assertThen c d fun _ => done ()

/-- The circuit cannot be built, for example because the Go code would panic. -/
def fail (msg : String) : Circ F α := failed msg

/-- Some choice of hint values satisfies every assertion and ends in `Q`. -/
def Sat : Circ F α → (α → Prop) → Prop
  | done a, Q => Q a
  | hintThen _ k, Q => ∃ v, (k v).Sat Q
  | assertThen c _ k, Q => c ∧ (k ()).Sat Q
  | failed _, _ => False

/-- The honest prover, which takes every hint from its hint function. -/
def run : Circ F α → Except String α
  | done a => .ok a
  | hintThen h k => (k h).run
  | assertThen _ d k =>
    match d with
    | isTrue _ => (k ()).run
    | isFalse _ => .error "constraint not satisfied"
  | failed m => .error m

theorem bind_eq (x : Circ F α) (f : α → Circ F β) : x >>= f = x.bind f := rfl

instance : LawfulMonad (Circ F) := LawfulMonad.mk'
  (id_map := fun x => by
    show x.bind (fun a => done (id a)) = x
    induction x with
    | done a => rfl
    | hintThen h k ih => simp only [bind, ih]
    | assertThen c d k ih => simp only [bind, ih]
    | failed m => rfl)
  (pure_bind := fun _ _ => rfl)
  (bind_assoc := fun x f g => by
    show (x.bind f).bind g = x.bind fun a => (f a).bind g
    induction x with
    | done a => rfl
    | hintThen h k ih => simp only [bind, ih]
    | assertThen c d k ih => simp only [bind, ih]
    | failed m => rfl)

@[simp] theorem sat_pure (a : α) (Q : α → Prop) : (pure a : Circ F α).Sat Q ↔ Q a := Iff.rfl

@[simp] theorem sat_bind (x : Circ F α) (f : α → Circ F β) (Q : β → Prop) :
    (x >>= f).Sat Q ↔ x.Sat fun a => (f a).Sat Q := by
  induction x with
  | done a => rfl
  | hintThen h k ih => exact exists_congr fun v => ih v
  | assertThen c d k ih => exact and_congr Iff.rfl (ih ())
  | failed m => rfl

@[simp] theorem sat_map (f : α → β) (x : Circ F α) (Q : β → Prop) :
    (f <$> x).Sat Q ↔ x.Sat fun a => Q (f a) := by
  rw [← bind_pure_comp, sat_bind]
  rfl

@[simp] theorem sat_hint (h : F) (Q : F → Prop) : (hint h).Sat Q ↔ ∃ v, Q v := Iff.rfl

@[simp] theorem sat_assert (c : Prop) [Decidable c] (Q : Unit → Prop) :
    (assert c : Circ F Unit).Sat Q ↔ c ∧ Q () := Iff.rfl

@[simp] theorem sat_fail (msg : String) (Q : α → Prop) : (fail msg : Circ F α).Sat Q ↔ False :=
  Iff.rfl

theorem Sat.mono {x : Circ F α} {Q Q' : α → Prop} (h : x.Sat Q) (hQ : ∀ a, Q a → Q' a) :
    x.Sat Q' := by
  induction x with
  | done a => exact hQ a h
  | hintThen _ k ih => exact h.imp fun v hv => ih v hv
  | assertThen c d k ih => exact ⟨h.1, ih () h.2⟩
  | failed m => exact h

theorem run_bind (x : Circ F α) (f : α → Circ F β) :
    (x >>= f).run = x.run >>= fun a => (f a).run := by
  induction x with
  | done a => rfl
  | hintThen h k ih => exact ih h
  | assertThen c d k ih =>
    show (assertThen c d fun u => (k u).bind f).run = _
    cases d with
    | isTrue _ => exact ih ()
    | isFalse _ => rfl
  | failed m => rfl

/-- An accepting honest run is a satisfying assignment. -/
theorem sat_of_run {x : Circ F α} {a : α} (h : x.run = .ok a) : x.Sat (· = a) := by
  induction x with
  | done b => exact Except.ok.inj h
  | hintThen hv k ih => exact ⟨hv, ih hv h⟩
  | assertThen c d k ih =>
    cases d with
    | isTrue hc => exact ⟨hc, ih () h⟩
    | isFalse _ => cases h
  | failed m => cases h

end Circ

end SP1Wrap
