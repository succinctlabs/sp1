import SP1Wrap.Circuit.Define
import SP1Wrap.Dsl.Semantics

/-!
`define_sound`: if the constraints of the wrap circuit are satisfiable, the constraint program
accepts the same public inputs on the KoalaBear witness that the circuit witness encodes.
-/

namespace SP1Wrap

open Circ Chip Gnark

/-- The KoalaBear witness that the circuit witness encodes. -/
def Assignment.abs (w : Assignment) : Dsl.Input where
  publicInput := w.publicInput
  vars := w.vars.toList
  felts := w.felts.toList.map fun v => (v.val : KB)
  exts := w.exts.toList.map fun e =>
    ⟨(e.1.val : KB), (e.2.1.val : KB), (e.2.2.1.val : KB), (e.2.2.2.val : KB)⟩

/-- What the witness range checks establish. -/
def Assignment.Canonical (w : Assignment) : Prop :=
  (∀ v ∈ w.felts.toList, v.val < KoalaBear.p) ∧
    ∀ e ∈ w.exts.toList, e.1.val < KoalaBear.p ∧ e.2.1.val < KoalaBear.p ∧
      e.2.2.1.val < KoalaBear.p ∧ e.2.2.2.val < KoalaBear.p

namespace State

def abs (s : State) : Dsl.State where
  vars := fun k => s.vars[k]?
  felts := fun k => s.felts[k]?.map Variable.abs
  exts := fun k => s.exts[k]?.map ExtVariable.abs

/-- Every stored variable satisfies the chip invariant. -/
def Ok (s : State) : Prop :=
  (∀ (k : String) (v : Variable), s.felts[k]? = some v → v.Ok) ∧
    ∀ (k : String) (e : ExtVariable), s.exts[k]? = some e → e.Ok

theorem getV_sat {s : State} {k : String} {Q : Fr → Prop} :
    (s.getV k).Sat Q ↔ ∃ v, s.vars[k]? = some v ∧ Q v := by
  unfold getV
  cases s.vars[k]? <;> simp

theorem getF_sat {s : State} {k : String} {Q : Variable → Prop} :
    (s.getF k).Sat Q ↔ ∃ v, s.felts[k]? = some v ∧ Q v := by
  unfold getF
  cases s.felts[k]? <;> simp

theorem getE_sat {s : State} {k : String} {Q : ExtVariable → Prop} :
    (s.getE k).Sat Q ↔ ∃ v, s.exts[k]? = some v ∧ Q v := by
  unfold getE
  cases s.exts[k]? <;> simp

theorem abs_vars {s : State} {k : String} {v : Fr} (h : s.vars[k]? = some v) :
    s.abs.vars k = some v := h

theorem abs_felts {s : State} {k : String} {v : Variable} (h : s.felts[k]? = some v) :
    s.abs.felts k = some v.abs := by
  simp [abs, h]

theorem abs_exts {s : State} {k : String} {v : ExtVariable} (h : s.exts[k]? = some v) :
    s.abs.exts k = some v.abs := by
  simp [abs, h]

theorem abs_setV (s : State) (k : String) (v : Fr) : (s.setV k v).abs = s.abs.setV k v := by
  simp only [abs, setV, Dsl.State.setV, Std.TreeMap.getElem?_insert, Std.compare_eq_iff_eq]

theorem abs_setF (s : State) (k : String) (v : Variable) :
    (s.setF k v).abs = s.abs.setF k v.abs := by
  simp only [abs, setF, Dsl.State.setF, Std.TreeMap.getElem?_insert, Std.compare_eq_iff_eq,
    Dsl.State.mk.injEq, true_and]
  refine ⟨funext fun a => ?_, trivial⟩
  split_ifs <;> rfl

theorem abs_setE (s : State) (k : String) (v : ExtVariable) :
    (s.setE k v).abs = s.abs.setE k v.abs := by
  simp only [abs, setE, Dsl.State.setE, Std.TreeMap.getElem?_insert, Std.compare_eq_iff_eq,
    Dsl.State.mk.injEq, true_and]
  refine funext fun a => ?_
  split_ifs <;> rfl

theorem Ok.setV {s : State} (hs : s.Ok) (k : String) (v : Fr) : (s.setV k v).Ok := hs

theorem Ok.setF {s : State} (hs : s.Ok) (k : String) {v : Variable} (hv : v.Ok) :
    (s.setF k v).Ok := by
  refine ⟨fun a u hu => ?_, hs.2⟩
  simp only [State.setF, Std.TreeMap.getElem?_insert, Std.compare_eq_iff_eq] at hu
  split_ifs at hu
  · exact Option.some.inj hu ▸ hv
  · exact hs.1 a u hu

theorem Ok.setE {s : State} (hs : s.Ok) (k : String) {v : ExtVariable} (hv : v.Ok) :
    (s.setE k v).Ok := by
  refine ⟨hs.1, fun a u hu => ?_⟩
  simp only [State.setE, Std.TreeMap.getElem?_insert, Std.compare_eq_iff_eq] at hu
  split_ifs at hu
  · exact Option.some.inj hu ▸ hv
  · exact hs.2 a u hu

theorem abs_setVs (s : State) (ks : List String) (vs : List Fr) :
    (s.setVs ks vs).abs = s.abs.setVs ks vs := by
  induction ks generalizing s vs with
  | nil => rfl
  | cons k ks ih =>
    cases vs with
    | nil => rfl
    | cons v vs => simp only [setVs, Dsl.State.setVs, ih, abs_setV]

theorem Ok.setVs {s : State} (hs : s.Ok) (ks : List String) (vs : List Fr) :
    (s.setVs ks vs).Ok := by
  induction ks generalizing s vs with
  | nil => exact hs
  | cons k ks ih =>
    cases vs with
    | nil => exact hs
    | cons v vs => exact ih (hs.setV k v) vs

theorem abs_setFs {vs : List Variable} {xs : List KB} (h : Poseidon2KoalaBear.Rep vs xs)
    (s : State) (ks : List String) : (s.setFs ks vs).abs = s.abs.setFs ks xs := by
  induction h generalizing s ks with
  | nil => cases ks <;> rfl
  | cons hvx _ ih =>
    cases ks with
    | nil => rfl
    | cons k ks => simp only [setFs, Dsl.State.setFs, ih, abs_setF, hvx.2]

theorem Ok.setFs {s : State} (hs : s.Ok) {vs : List Variable} {xs : List KB}
    (h : Poseidon2KoalaBear.Rep vs xs) (ks : List String) : (s.setFs ks vs).Ok := by
  induction h generalizing s ks with
  | nil => cases ks <;> exact hs
  | cons hvx _ ih =>
    cases ks with
    | nil => exact hs
    | cons k ks => exact ih (hs.setF k hvx.1) ks


theorem abs_setF_same {s : State} {k : String} {v v' : Variable} (h : s.felts[k]? = some v)
    (hv : v'.abs = v.abs) : (s.setF k v').abs = s.abs := by
  rw [abs_setF]
  simp only [Dsl.State.setF]
  congr 1
  funext a
  split_ifs with hka
  · subst hka
    simp [h, hv]
  · rfl

theorem abs_setE_same {s : State} {k : String} {v v' : ExtVariable} (h : s.exts[k]? = some v)
    (hv : v'.abs = v.abs) : (s.setE k v').abs = s.abs := by
  rw [abs_setE]
  simp only [Dsl.State.setE]
  congr 1
  funext a
  split_ifs with hka
  · subst hka
    simp [h, hv]
  · rfl

theorem mapM_getF_sat {s : State} {names : List String} {Q : List Variable → Prop}
    (h : (names.mapM s.getF).Sat Q) :
    ∃ vs, List.Forall₂ (fun k v => s.felts[k]? = some v) names vs ∧ Q vs := by
  induction names generalizing Q with
  | nil => exact ⟨[], .nil, by simpa using h⟩
  | cons k ks ih =>
    simp only [List.mapM_cons, sat_bind, getF_sat, sat_pure] at h
    obtain ⟨v, hv, h⟩ := h
    obtain ⟨vs, hvs, hQ⟩ := ih h
    exact ⟨v :: vs, .cons hv hvs, hQ⟩

theorem mapM_abs_felts {s : State} {names : List String} {vs : List Variable}
    (h : List.Forall₂ (fun k v => s.felts[k]? = some v) names vs) :
    names.mapM s.abs.felts = some (vs.map Variable.abs) := by
  induction h with
  | nil => rfl
  | cons hkv _ ih => simp [List.mapM_cons, abs_felts hkv, ih]

theorem rep_of_lookup {s : State} (hs : s.Ok) {names : List String} {vs : List Variable}
    (h : List.Forall₂ (fun k v => s.felts[k]? = some v) names vs) :
    Poseidon2KoalaBear.Rep vs (vs.map Variable.abs) := by
  induction h with
  | nil => exact .nil
  | cons hkv _ ih => exact .cons ⟨hs.1 _ _ hkv, rfl⟩ ih

end State

private theorem ofBase_inv (a : KB) : KBExt.ofBase a⁻¹ = (KBExt.ofBase a)⁻¹ := by
  by_cases ha : a = 0
  · subst ha
    rw [inv_zero]
    exact inv_zero.symm
  · refine eq_inv_of_mul_eq_one_right ?_
    ext <;> simp [mul_inv_cancel₀ ha]

private theorem ofBase_ne_zero {a : KB} (ha : a ≠ 0) : KBExt.ofBase a ≠ 0 :=
  fun h => ha (congrArg KBExt.c0 h)

private theorem ok_lt {v : Variable} (hv : v.Ok) : v.ub < 2 ^ 253 := lt_trans hv.2 (by norm_num)

private theorem newF_ok {v : Fr} (hv : v.val < KoalaBear.p) :
    (newF v).Ok ∧ (newF v).abs = (v.val : KB) :=
  ⟨⟨by show v.val ≤ KoalaBear.p - 1; omega,
    by show KoalaBear.p - 1 < 2 ^ 119; have := KoalaBear.p_lt; omega⟩, rfl⟩

private theorem abs_of_bool {b : Variable} (h : b.value = 0 ∨ b.value = 1) :
    (b.abs = 0 ∨ b.abs = 1) ∧ (b.abs = 1 ↔ b.value = 1) := by
  rcases h with h | h
  · have h0 : b.abs = 0 := by simp [Variable.abs, h]
    refine ⟨.inl h0, ?_⟩
    rw [h0, h]
    exact ⟨fun e => absurd e zero_ne_one, fun e => absurd e zero_ne_one⟩
  · have h1 : b.abs = 1 := by
      have : (1 : Fr).val = 1 := ZMod.val_one _
      simp [Variable.abs, h, this]
    exact ⟨.inr h1, fun _ => h, fun _ => h1⟩

/-- One step of the circuit simulates one step of the program. -/
theorem step_sound {g : Bool} {w : Assignment} {s : State} {op : Op} {Q : State → Prop}
    (hs : s.Ok) (hw : w.Canonical) (hop : op.WellFormed) (h : (step g w s op).Sat Q) :
    ∃ s' : State, s'.Ok ∧ Dsl.step w.abs s.abs op = some s'.abs ∧ Q s' := by
  cases op with
  | immV dst c =>
    simp only [step, sat_pure] at h
    exact ⟨_, hs.setV _ _, by simp [Dsl.step, State.abs_setV], h⟩
  | immF dst c =>
    have hc : c < KoalaBear.p := hop
    simp only [step, sat_pure] at h
    exact ⟨_, hs.setF _ (newFConst_canon hc).ok,
      by simp [Dsl.step, State.abs_setF, newFConst_abs hc], h⟩
  | immE dst c0 c1 c2 c3 =>
    obtain ⟨h0, h1, h2, h3⟩ : c0 < KoalaBear.p ∧ c1 < KoalaBear.p ∧ c2 < KoalaBear.p ∧
      c3 < KoalaBear.p := hop
    simp only [step, sat_pure] at h
    refine ⟨_, hs.setE _ ⟨(newFConst_canon h0).ok, (newFConst_canon h1).ok,
      (newFConst_canon h2).ok, (newFConst_canon h3).ok⟩, ?_, h⟩
    simp [Dsl.step, State.abs_setE, ExtVariable.abs, newEConst, newFConst_abs h0,
      newFConst_abs h1, newFConst_abs h2, newFConst_abs h3]
  | arithV o dst a b =>
    cases o
    all_goals
      simp only [step, sat_bind, State.getV_sat, sat_pure] at h
      obtain ⟨x, hx, y, hy, h⟩ := h
      exact ⟨_, hs.setV _ _, by
        simp [Dsl.step, Dsl.arithV, State.abs_vars hx, State.abs_vars hy, State.abs_setV], h⟩
  | arithF o dst a b =>
    cases o
    all_goals
      simp only [step, sat_bind, State.getF_sat, sat_pure] at h
      obtain ⟨x, hx, y, hy, h⟩ := h
      have hxo := hs.1 _ _ hx
      have hyo := hs.1 _ _ hy
    · obtain ⟨z, hz, hzabs, hQ⟩ := addF_sat hxo hyo h
      exact ⟨_, hs.setF _ hz, by
        simp [Dsl.step, Dsl.arith, State.abs_felts hx, State.abs_felts hy, State.abs_setF,
          hzabs], hQ⟩
    · obtain ⟨z, hz, hzabs, hQ⟩ := subF_sat hxo hyo h
      exact ⟨_, hs.setF _ hz, by
        simp [Dsl.step, Dsl.arith, State.abs_felts hx, State.abs_felts hy, State.abs_setF,
          hzabs], hQ⟩
    · obtain ⟨z, hz, hzabs, hQ⟩ := mulF_sat hxo hyo h
      exact ⟨_, hs.setF _ hz, by
        simp [Dsl.step, Dsl.arith, State.abs_felts hx, State.abs_felts hy, State.abs_setF,
          hzabs], hQ⟩
    · obtain ⟨z, hz, hne, hzabs, hQ⟩ := divF_sat hxo hyo h
      exact ⟨_, hs.setF _ hz, by
        simp [Dsl.step, Dsl.arith, State.abs_felts hx, State.abs_felts hy, State.abs_setF,
          hzabs, hne], hQ⟩
  | arithE o dst a b =>
    cases o
    all_goals
      simp only [step, sat_bind, State.getE_sat, sat_pure] at h
      obtain ⟨x, hx, y, hy, h⟩ := h
      have hxo := hs.2 _ _ hx
      have hyo := hs.2 _ _ hy
    · obtain ⟨z, hz, hzabs, hQ⟩ := addE_sat hxo hyo h
      exact ⟨_, hs.setE _ hz, by
        simp [Dsl.step, Dsl.arith, State.abs_exts hx, State.abs_exts hy, State.abs_setE,
          hzabs], hQ⟩
    · obtain ⟨z, hz, hzabs, hQ⟩ := subE_sat hxo hyo h
      exact ⟨_, hs.setE _ hz, by
        simp [Dsl.step, Dsl.arith, State.abs_exts hx, State.abs_exts hy, State.abs_setE,
          hzabs], hQ⟩
    · obtain ⟨z, hz, hzabs, hQ⟩ := mulE_sat hxo hyo h
      exact ⟨_, hs.setE _ hz, by
        simp [Dsl.step, Dsl.arith, State.abs_exts hx, State.abs_exts hy, State.abs_setE,
          hzabs], hQ⟩
    · obtain ⟨z, hz, hne, hzabs, hQ⟩ := divE_sat hxo hyo h
      exact ⟨_, hs.setE _ hz, by
        simp [Dsl.step, Dsl.arith, State.abs_exts hx, State.abs_exts hy, State.abs_setE,
          hzabs, hne], hQ⟩
  | arithEF o dst a b =>
    cases o
    all_goals
      simp only [step, sat_bind, State.getE_sat, State.getF_sat, sat_pure] at h
      obtain ⟨x, hx, y, hy, h⟩ := h
      have hxo := hs.2 _ _ hx
      have hyo := hs.1 _ _ hy
    · obtain ⟨z, hz, hzabs, hQ⟩ := addEF_sat hxo hyo h
      exact ⟨_, hs.setE _ hz, by
        simp [Dsl.step, Dsl.arith, State.abs_exts hx, State.abs_felts hy, State.abs_setE,
          hzabs], hQ⟩
    · obtain ⟨z, hz, hzabs, hQ⟩ := subEF_sat hxo hyo h
      exact ⟨_, hs.setE _ hz, by
        simp [Dsl.step, Dsl.arith, State.abs_exts hx, State.abs_felts hy, State.abs_setE,
          hzabs], hQ⟩
    · obtain ⟨z, hz, hzabs, hQ⟩ := mulEF_sat hxo hyo h
      exact ⟨_, hs.setE _ hz, by
        simp [Dsl.step, Dsl.arith, State.abs_exts hx, State.abs_felts hy, State.abs_setE,
          hzabs], hQ⟩
    · obtain ⟨z, hz, hne, hzabs, hQ⟩ := divEF_sat hxo hyo h
      exact ⟨_, hs.setE _ hz, by
        simp [Dsl.step, Dsl.arith, State.abs_exts hx, State.abs_felts hy, State.abs_setE,
          hzabs, ofBase_ne_zero hne, ofBase_inv, div_eq_mul_inv], hQ⟩
  | negE dst a =>
    simp only [step, sat_bind, State.getE_sat, sat_pure] at h
    obtain ⟨x, hx, h⟩ := h
    obtain ⟨z, hz, hzabs, hQ⟩ := negE_sat (hs.2 _ _ hx) h
    exact ⟨_, hs.setE _ hz, by simp [Dsl.step, State.abs_exts hx, State.abs_setE, hzabs], hQ⟩
  | invE dst a =>
    simp only [step, sat_bind, State.getE_sat, sat_pure] at h
    obtain ⟨x, hx, h⟩ := h
    obtain ⟨z, hz, hne, hzabs, hQ⟩ := invE_sat (hs.2 _ _ hx) h
    exact ⟨_, hs.setE _ hz, by
      simp [Dsl.step, State.abs_exts hx, State.abs_setE, hzabs, hne], hQ⟩
  | num2BitsV outs x n =>
    simp only [step, sat_bind, State.getV_sat] at h
    obtain ⟨v, hv, h⟩ := h
    obtain ⟨hlt, h⟩ := toBinary_sat h
    split_ifs at h with hlen
    · exact ⟨_, hs.setVs _ _, by
        simp [Dsl.step, State.abs_vars hv, hlt, hlen, State.abs_setVs], h⟩
    · exact absurd h (by simp)
  | num2BitsF outs x =>
    simp only [step, sat_bind, State.getF_sat] at h
    obtain ⟨f, hf, h⟩ := h
    have h := toBinaryF_sat (hs.1 _ _ hf) h
    split_ifs at h with hlen
    · exact ⟨_, hs.setVs _ _, by
        simp [Dsl.step, State.abs_felts hf, hlen, State.abs_setVs], h⟩
    · exact absurd h (by simp)
  | permute a b c =>
    simp only [step, sat_bind, State.getV_sat, sat_pure] at h
    obtain ⟨x, hx, y, hy, z, hz, h⟩ := h
    exact ⟨_, ((hs.setV _ _).setV _ _).setV _ _, by
      simp [Dsl.step, State.abs_vars hx, State.abs_vars hy, State.abs_vars hz,
        State.abs_setV], h⟩
  | permuteKoalaBear names =>
    simp only [step] at h
    split_ifs at h with hlen
    · simp only [sat_bind, sat_pure] at h
      obtain ⟨state, hstate, h⟩ := State.mapM_getF_sat h
      obtain ⟨out, hout, hQ⟩ := Poseidon2KoalaBear.permuteKb_sat (State.rep_of_lookup hs hstate) h
      exact ⟨_, hs.setFs hout _, by
        simp [Dsl.step, hlen, State.mapM_abs_felts hstate, State.abs_setFs hout], hQ⟩
    · exact absurd h (by simp)
  | selectV dst cond a b =>
    simp only [step, sat_bind, State.getV_sat, select_sat, sat_pure] at h
    obtain ⟨c, hc, x, hx, y, hy, hbool, hQ⟩ := h
    exact ⟨_, hs.setV _ _, by
      simp [Dsl.step, State.abs_vars hc, State.abs_vars hx, State.abs_vars hy, hbool,
        State.abs_setV], hQ⟩
  | selectF dst cond a b =>
    simp only [step, sat_bind, State.getV_sat, State.getF_sat, sat_pure] at h
    obtain ⟨c, hc, x, hx, y, hy, h⟩ := h
    obtain ⟨z, hz, hbool, hzabs, hQ⟩ := selectF_sat (hs.1 _ _ hx) (hs.1 _ _ hy) h
    exact ⟨_, hs.setF _ hz, by
      simp [Dsl.step, State.abs_vars hc, State.abs_felts hx, State.abs_felts hy, hbool,
        State.abs_setF, hzabs], hQ⟩
  | selectE dst cond a b =>
    simp only [step, sat_bind, State.getV_sat, State.getE_sat, sat_pure] at h
    obtain ⟨c, hc, x, hx, y, hy, h⟩ := h
    obtain ⟨z, hz, hbool, hzabs, hQ⟩ := selectE_sat (hs.2 _ _ hx) (hs.2 _ _ hy) h
    exact ⟨_, hs.setE _ hz, by
      simp [Dsl.step, State.abs_vars hc, State.abs_exts hx, State.abs_exts hy, hbool,
        State.abs_setE, hzabs], hQ⟩
  | ext2Felt o0 o1 o2 o3 e =>
    simp only [step, sat_bind, State.getE_sat, sat_pure] at h
    obtain ⟨x, hx, h⟩ := h
    obtain ⟨h0, h1, h2, h3⟩ := hs.2 _ _ hx
    exact ⟨_, (((hs.setF _ h0).setF _ h1).setF _ h2).setF _ h3, by
      simp [Dsl.step, State.abs_exts hx, State.abs_setF, ExtVariable.abs], h⟩
  | assertEqV a b =>
    simp only [step, sat_bind, State.getV_sat, assertIsEqual_sat, sat_pure] at h
    obtain ⟨x, hx, y, hy, heq, hQ⟩ := h
    exact ⟨s, hs, by simp [Dsl.step, State.abs_vars hx, State.abs_vars hy, heq], hQ⟩
  | assertEqF a b =>
    simp only [step, sat_bind, State.getF_sat, sat_pure] at h
    obtain ⟨x, hx, y, hy, h⟩ := h
    obtain ⟨x2, y2, hx2, hy2, ex, ey, heq, hQ⟩ := assertIsEqualF_sat (hs.1 _ _ hx) (hs.1 _ _ hy) h
    refine ⟨_, (hs.setF _ hx2.ok).setF _ hy2.ok, ?_, hQ⟩
    have h1 : (s.setF a x2).abs = s.abs := State.abs_setF_same hx ex
    have hy' : (s.setF a x2).felts[b]? = some y ∨ (s.setF a x2).felts[b]? = some x2 := by
      simp only [State.setF, Std.TreeMap.getElem?_insert, Std.compare_eq_iff_eq]
      split_ifs
      · exact .inr rfl
      · exact .inl hy
    have h2 : ((s.setF a x2).setF b y2).abs = s.abs := by
      rcases hy' with hy' | hy'
      · rw [State.abs_setF_same hy' ey, h1]
      · rw [State.abs_setF_same hy' (by rw [ey, ex, heq]), h1]
    rw [h2]
    simp [Dsl.step, State.abs_felts hx, State.abs_felts hy, heq]
  | assertNeF a b =>
    simp only [step, sat_bind, State.getF_sat, sat_pure] at h
    obtain ⟨x, hx, y, hy, h⟩ := h
    obtain ⟨hne, hQ⟩ := assertNotEqualF_sat (hs.1 _ _ hx) (hs.1 _ _ hy) h
    exact ⟨s, hs, by simp [Dsl.step, State.abs_felts hx, State.abs_felts hy, hne], hQ⟩
  | assertEqE a b =>
    simp only [step, sat_bind, State.getE_sat, sat_pure] at h
    obtain ⟨x, hx, y, hy, h⟩ := h
    obtain ⟨x2, y2, hx2, hy2, ex, ey, heq, hQ⟩ := assertIsEqualE_sat (hs.2 _ _ hx) (hs.2 _ _ hy) h
    refine ⟨_, (hs.setE _ hx2.ok).setE _ hy2.ok, ?_, hQ⟩
    have h1 : (s.setE a x2).abs = s.abs := State.abs_setE_same hx ex
    have hy' : (s.setE a x2).exts[b]? = some y ∨ (s.setE a x2).exts[b]? = some x2 := by
      simp only [State.setE, Std.TreeMap.getElem?_insert, Std.compare_eq_iff_eq]
      split_ifs
      · exact .inr rfl
      · exact .inl hy
    have h2 : ((s.setE a x2).setE b y2).abs = s.abs := by
      rcases hy' with hy' | hy'
      · rw [State.abs_setE_same hy' ey, h1]
      · rw [State.abs_setE_same hy' (by rw [ey, ex, heq]), h1]
    rw [h2]
    simp [Dsl.step, State.abs_exts hx, State.abs_exts hy, heq]
  | printV a =>
    simp only [step, sat_pure] at h
    exact ⟨s, hs, by simp [Dsl.step], h⟩
  | printF a =>
    simp only [step, sat_bind, State.getF_sat, sat_pure] at h
    obtain ⟨x, hx, h⟩ := h
    obtain ⟨_, _, _, hQ⟩ := reduceSlow_sat (hs.1 _ _ hx).1 (ok_lt (hs.1 _ _ hx)) h
    exact ⟨s, hs, by simp [Dsl.step, State.abs_felts hx], hQ⟩
  | printE a =>
    simp only [step, sat_bind, State.getE_sat, sat_pure] at h
    obtain ⟨x, hx, h⟩ := h
    obtain ⟨_, _, _, hQ⟩ := reduceE_sat (hs.2 _ _ hx) h
    exact ⟨s, hs, by simp [Dsl.step, State.abs_exts hx], hQ⟩
  | witnessV dst i =>
    simp only [step] at h
    split at h
    · rename_i v hv
      simp only [sat_pure] at h
      exact ⟨_, hs.setV _ _, by
        simp [Dsl.step, Assignment.abs, hv, State.abs_setV], h⟩
    · exact absurd h (by simp)
  | witnessF dst i =>
    simp only [step] at h
    split at h
    · rename_i v hv
      simp only [sat_pure] at h
      have hmem : v ∈ w.felts.toList := by
        rw [← Array.getElem?_toList] at hv
        exact List.mem_of_getElem? hv
      obtain ⟨hok, habs⟩ := newF_ok (hw.1 v hmem)
      exact ⟨_, hs.setF _ hok, by
        simp [Dsl.step, Assignment.abs, hv, State.abs_setF, habs], h⟩
    · exact absurd h (by simp)
  | witnessE dst i =>
    simp only [step] at h
    split at h
    · rename_i e he
      simp only [sat_pure] at h
      have hmem : e ∈ w.exts.toList := by
        rw [← Array.getElem?_toList] at he
        exact List.mem_of_getElem? he
      obtain ⟨h0, h1, h2, h3⟩ := hw.2 e hmem
      exact ⟨_, hs.setE _ ⟨(newF_ok h0).1, (newF_ok h1).1, (newF_ok h2).1, (newF_ok h3).1⟩, by
        simp [Dsl.step, Assignment.abs, he, State.abs_setE, ExtVariable.abs, (newF_ok h0).2,
          (newF_ok h1).2, (newF_ok h2).2, (newF_ok h3).2], h⟩
    · exact absurd h (by simp)
  | commit input a =>
    simp only [step, sat_bind, State.getV_sat, assertIsEqual_sat, sat_pure] at h
    obtain ⟨v, hv, heq, hQ⟩ := h
    exact ⟨s, hs, by simp [Dsl.step, Assignment.abs, State.abs_vars hv, heq], hQ⟩
  | felts2Ext dst a b c d =>
    simp only [step, sat_bind, State.getF_sat, sat_pure] at h
    obtain ⟨x0, h0, x1, h1, x2, h2, x3, h3, h⟩ := h
    exact ⟨_, hs.setE _ ⟨hs.1 _ _ h0, hs.1 _ _ h1, hs.1 _ _ h2, hs.1 _ _ h3⟩, by
      simp [Dsl.step, State.abs_felts h0, State.abs_felts h1, State.abs_felts h2,
        State.abs_felts h3, State.abs_setE, ExtVariable.abs], h⟩
  | felt2Var dst a =>
    simp only [step, sat_bind, State.getF_sat, sat_pure] at h
    obtain ⟨x, hx, h⟩ := h
    obtain ⟨y, hy, hyabs, hQ⟩ := reduceSlow_sat (hs.1 _ _ hx).1 (ok_lt (hs.1 _ _ hx)) h
    refine ⟨_, (hs.setF _ hy.ok).setV _ _, ?_, hQ⟩
    have hval : (x.abs.cast : Fr) = y.value := by
      rw [← ZMod.natCast_val, ← hyabs, hy.abs_val, ZMod.natCast_zmod_val]
    rw [State.abs_setV, State.abs_setF_same hx hyabs]
    simp [Dsl.step, State.abs_felts hx, hval]
  | reduceE a =>
    simp only [step, sat_bind, State.getE_sat, sat_pure] at h
    obtain ⟨x, hx, h⟩ := h
    obtain ⟨y, hy, hyabs, hQ⟩ := reduceE_sat (hs.2 _ _ hx) h
    refine ⟨_, hs.setE _ hy.ok, ?_, hQ⟩
    rw [State.abs_setE_same hx hyabs]
    simp [Dsl.step, State.abs_exts hx]
  | eqEval acc bit x =>
    simp only [step, sat_bind, State.getF_sat, State.getE_sat, sat_pure] at h
    obtain ⟨b, hb, h⟩ := h
    obtain ⟨hbool, h⟩ := checkBool_sat h
    obtain ⟨value, hvalue, h⟩ := h
    have hb' : (⟨b.value, 1⟩ : Variable).Ok := by
      refine ⟨?_, by show (1 : ℕ) < 2 ^ 119; norm_num⟩
      show b.value.val ≤ 1
      rcases hbool with h0 | h1
      · simp [h0]
      · rw [h1, ZMod.val_one]
    have hs1 : (s.setF bit ⟨b.value, 1⟩).Ok := hs.setF _ hb'
    have habs1 : (s.setF bit ⟨b.value, 1⟩).abs = s.abs := State.abs_setF_same hb rfl
    have hvalue' : s.exts[x]? = some value := hvalue
    obtain ⟨omv, homv, homvabs, h⟩ := subE_sat newEConst_one.1.ok (hs.2 _ _ hvalue') h
    obtain ⟨mul, hmul, -, hmulabs, h⟩ := selectE_sat (hs.2 _ _ hvalue') homv h
    obtain ⟨a, ha, h⟩ := h
    have ha' : s.exts[acc]? = some a := ha
    obtain ⟨z, hz, hzabs, hQ⟩ := mulE_sat (hs.2 _ _ ha') hmul h
    refine ⟨_, hs1.setE _ hz, ?_, hQ⟩
    obtain ⟨hbabs, hiff⟩ := abs_of_bool hbool
    rw [State.abs_setE, habs1, hzabs, hmulabs, homvabs, newEConst_one.2]
    simp only [Dsl.step, State.abs_felts hb, State.abs_exts hvalue', State.abs_exts ha',
      Option.bind_eq_bind, Option.bind_some, hbabs, ite_true, Option.pure_def]
    by_cases hv1 : b.value = 1
    · simp [hv1, hiff.mpr hv1]
    · have hb1 : ¬b.abs = 1 := fun e => hv1 (hiff.mp e)
      simp [hv1, hb1]


private theorem foldlM_step_sound {g : Bool} {w : Assignment} (hw : w.Canonical) :
    ∀ {ops : List Op} {s : State} {Q : State → Prop}, (∀ op ∈ ops, op.WellFormed) → s.Ok →
    (ops.foldlM (step g w) s).Sat Q →
    ∃ s' : State, s'.Ok ∧ ops.foldlM (Dsl.step w.abs) s.abs = some s'.abs ∧ Q s'
  | [], s, _, _, hs, h => ⟨s, hs, rfl, h⟩
  | op :: ops, _, _, hops, hs, h => by
    simp only [List.foldlM_cons, sat_bind] at h
    obtain ⟨s1, hs1, habs1, h⟩ := step_sound hs hw (hops op List.mem_cons_self) h
    obtain ⟨s2, hs2, habs2, hQ⟩ := foldlM_step_sound (ops := ops) hw
      (fun o ho => hops o (List.mem_cons_of_mem _ ho)) hs1 h
    exact ⟨s2, hs2, by simp [List.foldlM_cons, habs1, habs2], hQ⟩

private theorem sat_forM {α : Type} {f : α → Circ Fr Unit} {P : α → Prop}
    (hf : ∀ a (Q : Unit → Prop), (f a).Sat Q → P a ∧ Q ()) :
    ∀ {l : List α} {Q : Unit → Prop}, (l.forM f).Sat Q → (∀ a ∈ l, P a) ∧ Q ()
  | [], _, h => ⟨fun _ ha => absurd ha List.not_mem_nil, h⟩
  | a :: l, _, h => by
    simp only [List.forM_eq_forM, List.forM_cons, sat_bind] at h
    obtain ⟨ha, h⟩ := hf a _ h
    obtain ⟨hl, hQ⟩ := sat_forM hf (l := l) h
    exact ⟨by simpa using ⟨ha, hl⟩, hQ⟩

private theorem rangeCheckWitness_sat {g : Bool} {w : Assignment} {Q : Unit → Prop}
    (h : (rangeCheckWitness g w).Sat Q) : w.Canonical ∧ Q () := by
  simp only [rangeCheckWitness, sat_bind] at h
  obtain ⟨hfelts, h⟩ := sat_forM (P := fun v => v.val < KoalaBear.p)
    (fun _ _ => koalaBearRangeCheck_sat) h
  obtain ⟨hexts, hQ⟩ := sat_forM (P := fun e : Fr × Fr × Fr × Fr => e.1.val < KoalaBear.p ∧
    e.2.1.val < KoalaBear.p ∧ e.2.2.1.val < KoalaBear.p ∧ e.2.2.2.val < KoalaBear.p)
    (fun e Q' h' => by
      simp only [sat_bind] at h'
      obtain ⟨h0, h'⟩ := koalaBearRangeCheck_sat h'
      obtain ⟨h1, h'⟩ := koalaBearRangeCheck_sat h'
      obtain ⟨h2, h'⟩ := koalaBearRangeCheck_sat h'
      obtain ⟨h3, h'⟩ := koalaBearRangeCheck_sat h'
      exact ⟨⟨h0, h1, h2, h3⟩, h'⟩) h
  exact ⟨⟨hfelts, hexts⟩, hQ⟩

/-- Soundness of the wrap circuit. -/
theorem define_sound {g : Bool} {w : Assignment} {ops : List Op}
    (hops : ∀ op ∈ ops, op.WellFormed) (h : (define g w ops).Sat fun _ => True) :
    Dsl.Accepts ops w.abs := by
  simp only [define, sat_bind, sat_pure] at h
  obtain ⟨hw, h⟩ := rangeCheckWitness_sat h
  have hempty : (({} : State)).Ok := ⟨fun k v hv => by simp at hv, fun k e he => by simp at he⟩
  obtain ⟨s', -, habs, -⟩ := foldlM_step_sound hw hops hempty h
  have habs0 : ({} : State).abs = ({} : Dsl.State) := by
    simp [State.abs]
  rw [habs0] at habs
  simp [Dsl.Accepts, habs]

/-- What an accepting run of `check-circuit` shows. -/
theorem define_run_sound {g : Bool} {w : Assignment} {ops : List Op}
    (hops : ∀ op ∈ ops, op.WellFormed) (h : (define g w ops).run = .ok ()) :
    Dsl.Accepts ops w.abs :=
  define_sound hops ((sat_of_run h).mono fun _ _ => trivial)

end SP1Wrap
