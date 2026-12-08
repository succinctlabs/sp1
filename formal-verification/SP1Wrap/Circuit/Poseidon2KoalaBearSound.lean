import SP1Wrap.Circuit.Poseidon2KoalaBear
import SP1Wrap.Circuit.KoalaBearChipSound
import Mathlib.Data.List.Forall2

/-!
`permute16` is Poseidon2 as a function on KoalaBear elements. When the constraints of the chip
`permuteKb` are satisfiable, its outputs stand for `permute16` of its inputs.
-/

namespace SP1Wrap.Poseidon2KoalaBear

open Circ Chip Poseidon2

/-- The 4x4 matrix of the external layer. -/
def mds4 (s0 s1 s2 s3 : KB) : KB × KB × KB × KB :=
  (2 * s0 + 3 * s1 + s2 + s3, s0 + 2 * s1 + 3 * s2 + s3, s0 + s1 + 2 * s2 + 3 * s3,
    3 * s0 + s1 + s2 + 2 * s3)

def mdsBlocksSpec : List KB → List KB
  | s0 :: s1 :: s2 :: s3 :: rest =>
    (mds4 s0 s1 s2 s3).1 :: (mds4 s0 s1 s2 s3).2.1 :: (mds4 s0 s1 s2 s3).2.2.1 ::
      (mds4 s0 s1 s2 s3).2.2.2 :: mdsBlocksSpec rest
  | _ => []

def blockSumsSpec (sums : List KB) : List KB → List KB
  | s0 :: s1 :: s2 :: s3 :: rest =>
    blockSumsSpec ((sums.zip [s0, s1, s2, s3]).map fun x => x.1 + x.2) rest
  | _ => sums

def addSumsSpec (sums : List KB) : List KB → List KB
  | s0 :: s1 :: s2 :: s3 :: rest =>
    (([s0, s1, s2, s3].zip sums).map fun x => x.1 + x.2) ++ addSumsSpec sums rest
  | _ => []

def externalLayer (state : List KB) : List KB :=
  let state := mdsBlocksSpec state
  addSumsSpec (blockSumsSpec (state.take 4) (state.drop 4)) state

def internalLayer (state : List KB) : List KB :=
  let sum := state.foldl (· + ·) 0
  ((state.zip matInternalDiagM1).map fun sd => sd.1 * (sd.2 : KB) + sum).map
    (· * (montyInverse : KB))

def externalRound (state : List KB) (rc : List ℕ) : List KB :=
  externalLayer (((state.zip rc).map fun sc => sc.1 + (sc.2 : KB)).map (· ^ 3))

def internalRound : List KB → List ℕ → List KB
  | s0 :: rest, c0 :: _ => internalLayer ((s0 + (c0 : KB)) ^ 3 :: rest)
  | state, _ => state

/-- Poseidon2 over KoalaBear with width 16 and S-box `x^3`. -/
def permute16 (state : List KB) : List KB :=
  let state := externalLayer state
  let state := (rc16.take 4).foldl externalRound state
  let state := ((rc16.drop 4).take 20).foldl internalRound state
  (rc16.drop 24).foldl externalRound state

/-- Each variable satisfies the chip invariant and stands for the matching element. -/
def Rep (vs : List Variable) (xs : List KB) : Prop :=
  List.Forall₂ (fun v x => v.Ok ∧ v.abs = x) vs xs

private theorem rep_mapM {f : Variable → Circ Fr Variable} {F : KB → KB}
    (hf : ∀ v, v.Ok → ∀ Q, (f v).Sat Q → ∃ w : Variable, w.Ok ∧ w.abs = F v.abs ∧ Q w)
    {vs : List Variable} {xs : List KB} (hrep : Rep vs xs) {Q : List Variable → Prop}
    (h : (vs.mapM f).Sat Q) : ∃ ws, Rep ws (xs.map F) ∧ Q ws := by
  induction hrep generalizing Q with
  | nil => exact ⟨[], .nil, by simpa using h⟩
  | cons hvx _ ih =>
    simp only [List.mapM_cons, sat_bind, sat_pure] at h
    obtain ⟨w, hw, hwabs, h⟩ := hf _ hvx.1 _ h
    obtain ⟨ws, hws, hQ⟩ := ih h
    exact ⟨w :: ws, .cons ⟨hw, by rw [hwabs, hvx.2]⟩ hws, hQ⟩

private theorem rep_zip_const {f : Variable × ℕ → Circ Fr Variable} {F : KB × ℕ → KB}
    {P : ℕ → Prop}
    (hf : ∀ v c, v.Ok → P c → ∀ Q, (f (v, c)).Sat Q →
      ∃ w : Variable, w.Ok ∧ w.abs = F (v.abs, c) ∧ Q w)
    {vs : List Variable} {xs : List KB} (hrep : Rep vs xs) {cs : List ℕ} (hcs : ∀ c ∈ cs, P c)
    {Q : List Variable → Prop} (h : ((vs.zip cs).mapM f).Sat Q) :
    ∃ ws, Rep ws ((xs.zip cs).map F) ∧ Q ws := by
  induction hrep generalizing cs Q with
  | nil => exact ⟨[], .nil, by simpa using h⟩
  | cons hvx _ ih =>
    cases cs with
    | nil => exact ⟨[], .nil, by simpa using h⟩
    | cons c cs =>
      simp only [List.zip_cons_cons, List.mapM_cons, sat_bind, sat_pure] at h
      obtain ⟨w, hw, hwabs, h⟩ := hf _ c hvx.1 (hcs c List.mem_cons_self) _ h
      obtain ⟨ws, hws, hQ⟩ := ih (fun d hd => hcs d (List.mem_cons_of_mem _ hd)) h
      exact ⟨w :: ws, .cons ⟨hw, by rw [hwabs, hvx.2]⟩ hws, hQ⟩

private theorem rep_zip_addF {g : Bool} {as bs : List Variable} {xs ys : List KB}
    (ha : Rep as xs) (hb : Rep bs ys) {Q : List Variable → Prop}
    (h : ((as.zip bs).mapM fun x => addF g x.1 x.2).Sat Q) :
    ∃ cs, Rep cs ((xs.zip ys).map fun x => x.1 + x.2) ∧ Q cs := by
  induction ha generalizing bs ys Q with
  | nil => exact ⟨[], .nil, by simpa using h⟩
  | cons hvx _ ih =>
    cases hb with
    | nil => exact ⟨[], .nil, by simpa using h⟩
    | cons hwy hb =>
      simp only [List.zip_cons_cons, List.mapM_cons, sat_bind, sat_pure] at h
      obtain ⟨c, hc, hcabs, h⟩ := addF_sat hvx.1 hwy.1 h
      obtain ⟨cs, hcs, hQ⟩ := ih hb h
      exact ⟨c :: cs, .cons ⟨hc, by rw [hcabs, hvx.2, hwy.2]⟩ hcs, hQ⟩

private theorem sboxPKb_sat {g : Bool} {v : Variable} {Q : Variable → Prop} (hv : v.Ok)
    (h : (sboxPKb g v).Sat Q) : ∃ w : Variable, w.Ok ∧ w.abs = v.abs ^ 3 ∧ Q w := by
  have hr := Bls12381.r_gt
  have hp := KoalaBear.p_lt
  have h0 : (0 : ℕ) < KoalaBear.p := KoalaBear.p_prime.pos
  simp only [sboxPKb, sat_bind] at h
  obtain ⟨y1, hy1, hy1abs, h⟩ := addF_sat hv (newFConst_canon h0).ok h
  obtain ⟨y2, hy2, hy2abs, h⟩ := reduceSlow_sat hy1.1 (lt_trans hy1.2 (by norm_num)) h
  have hlt := hy2.val_lt
  have hsq : y2.value.val * y2.value.val < 2 ^ 62 := by
    calc y2.value.val * y2.value.val < 2 ^ 31 * 2 ^ 31 :=
          Nat.mul_lt_mul'' (by omega) (by omega)
      _ = 2 ^ 62 := by norm_num
  have hcube : y2.value.val * (y2.value.val * y2.value.val) < 2 ^ 93 := by
    calc y2.value.val * (y2.value.val * y2.value.val) < 2 ^ 31 * 2 ^ 62 :=
          Nat.mul_lt_mul'' (by omega) hsq
      _ = 2 ^ 93 := by norm_num
  have hv2 : (y2.value * y2.value).val = y2.value.val * y2.value.val :=
    ZMod.val_mul_of_lt (by omega)
  have hv3 : (y2.value * (y2.value * y2.value)).val =
      y2.value.val * (y2.value.val * y2.value.val) := by
    rw [ZMod.val_mul_of_lt (by rw [hv2]; omega), hv2]
  have hle : y2.value.val * (y2.value.val * y2.value.val) ≤ KoalaBear.p ^ 3 := by
    rw [pow_succ, pow_two, Nat.mul_comm (KoalaBear.p * KoalaBear.p)]
    exact Nat.mul_le_mul hlt.le (Nat.mul_le_mul hlt.le hlt.le)
  have hp3 : KoalaBear.p ^ 3 < 2 ^ 253 := by norm_num [KoalaBear.p]
  obtain ⟨w, hw, hwabs, hQ⟩ := reduceSlow_sat
    (x := ⟨y2.value * (y2.value * y2.value), KoalaBear.p ^ 3⟩)
    (by show (y2.value * (y2.value * y2.value)).val ≤ _; rw [hv3]; exact hle) hp3 h
  refine ⟨w, hw.ok, ?_, hQ⟩
  rw [hwabs]
  show (((y2.value * (y2.value * y2.value)).val : ℕ) : KB) = _
  rw [hv3]
  push_cast
  have : ((y2.value.val : ℕ) : KB) = v.abs := by
    show y2.abs = _
    rw [hy2abs, hy1abs, newFConst_abs h0, Nat.cast_zero, add_zero]
  rw [this]
  ring

private theorem mdsLight4_sat {g : Bool} {s0 s1 s2 s3 : Variable}
    {Q : Variable × Variable × Variable × Variable → Prop} (h0 : s0.Ok) (h1 : s1.Ok)
    (h2 : s2.Ok) (h3 : s3.Ok) (h : (mdsLight4 g s0 s1 s2 s3).Sat Q) :
    ∃ n0 n1 n2 n3 : Variable, n0.Ok ∧ n1.Ok ∧ n2.Ok ∧ n3.Ok ∧
      (n0.abs, n1.abs, n2.abs, n3.abs) = mds4 s0.abs s1.abs s2.abs s3.abs ∧
      Q (n0, n1, n2, n3) := by
  simp only [mdsLight4, sat_bind, sat_pure] at h
  obtain ⟨t01, ht01, e01, h⟩ := addF_sat h0 h1 h
  obtain ⟨t23, ht23, e23, h⟩ := addF_sat h2 h3 h
  obtain ⟨t0123, ht0123, e0123, h⟩ := addF_sat ht01 ht23 h
  obtain ⟨t01123, ht01123, e01123, h⟩ := addF_sat ht0123 h1 h
  obtain ⟨t01233, ht01233, e01233, h⟩ := addF_sat ht0123 h3 h
  obtain ⟨d0, hd0, ed0, h⟩ := mulFConst_sat h0 (by norm_num) h
  obtain ⟨n3, hn3, en3, h⟩ := addF_sat ht01233 hd0 h
  obtain ⟨d2, hd2, ed2, h⟩ := mulFConst_sat h2 (by norm_num) h
  obtain ⟨n1, hn1, en1, h⟩ := addF_sat ht01123 hd2 h
  obtain ⟨n0, hn0, en0, h⟩ := addF_sat ht01123 ht01 h
  obtain ⟨n2, hn2, en2, h⟩ := addF_sat ht01233 ht23 h
  refine ⟨n0, n1, n2, n3, hn0, hn1, hn2, hn3, ?_, h⟩
  simp only [mds4, Prod.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [en0, e01123, e0123, e01, e23]; ring
  · rw [en1, e01123, e0123, e01, e23, ed2]; push_cast; ring
  · rw [en2, e01233, e0123, e01, e23]; ring
  · rw [en3, e01233, e0123, e01, e23, ed0]; push_cast; ring

private theorem mdsBlocks_sat {g : Bool} : ∀ {vs : List Variable} {xs : List KB}
    {Q : List Variable → Prop}, Rep vs xs → (mdsBlocks g vs).Sat Q →
    ∃ ws, Rep ws (mdsBlocksSpec xs) ∧ Q ws
  | s0 :: s1 :: s2 :: s3 :: rest, _, Q, hrep, h => by
    obtain ⟨x0, _, h0, hrep1, rfl⟩ := List.forall₂_cons_left_iff.mp hrep
    obtain ⟨x1, _, h1, hrep2, rfl⟩ := List.forall₂_cons_left_iff.mp hrep1
    obtain ⟨x2, _, h2, hrep3, rfl⟩ := List.forall₂_cons_left_iff.mp hrep2
    obtain ⟨x3, xs, h3, hrep4, rfl⟩ := List.forall₂_cons_left_iff.mp hrep3
    simp only [mdsBlocks, sat_bind, sat_pure] at h
    obtain ⟨n0, n1, n2, n3, hn0, hn1, hn2, hn3, heq, h⟩ := mdsLight4_sat h0.1 h1.1 h2.1 h3.1 h
    obtain ⟨ws, hws, hQ⟩ := mdsBlocks_sat hrep4 h
    rw [h0.2, h1.2, h2.2, h3.2] at heq
    simp only [Prod.ext_iff] at heq
    exact ⟨n0 :: n1 :: n2 :: n3 :: ws,
      .cons ⟨hn0, heq.1⟩ (.cons ⟨hn1, heq.2.1⟩ (.cons ⟨hn2, heq.2.2.1⟩ (.cons ⟨hn3, heq.2.2.2⟩
        hws))), hQ⟩
  | [], _, Q, hrep, h => by
    cases hrep
    exact ⟨[], .nil, h⟩
  | [_], _, Q, hrep, h => by
    obtain ⟨_, _, _, hrep1, rfl⟩ := List.forall₂_cons_left_iff.mp hrep
    cases hrep1
    exact ⟨[], .nil, h⟩
  | [_, _], _, Q, hrep, h => by
    obtain ⟨_, _, _, hrep1, rfl⟩ := List.forall₂_cons_left_iff.mp hrep
    obtain ⟨_, _, _, hrep2, rfl⟩ := List.forall₂_cons_left_iff.mp hrep1
    cases hrep2
    exact ⟨[], .nil, h⟩
  | [_, _, _], _, Q, hrep, h => by
    obtain ⟨_, _, _, hrep1, rfl⟩ := List.forall₂_cons_left_iff.mp hrep
    obtain ⟨_, _, _, hrep2, rfl⟩ := List.forall₂_cons_left_iff.mp hrep1
    obtain ⟨_, _, _, hrep3, rfl⟩ := List.forall₂_cons_left_iff.mp hrep2
    cases hrep3
    exact ⟨[], .nil, h⟩

private theorem blockSums_sat {g : Bool} : ∀ {vs sums : List Variable} {xs ss : List KB}
    {Q : List Variable → Prop}, Rep sums ss → Rep vs xs → (blockSums g sums vs).Sat Q →
    ∃ ws, Rep ws (blockSumsSpec ss xs) ∧ Q ws
  | s0 :: s1 :: s2 :: s3 :: rest, _, _, ss, Q, hsums, hrep, h => by
    obtain ⟨x0, _, h0, hrep1, rfl⟩ := List.forall₂_cons_left_iff.mp hrep
    obtain ⟨x1, _, h1, hrep2, rfl⟩ := List.forall₂_cons_left_iff.mp hrep1
    obtain ⟨x2, _, h2, hrep3, rfl⟩ := List.forall₂_cons_left_iff.mp hrep2
    obtain ⟨x3, xs, h3, hrep4, rfl⟩ := List.forall₂_cons_left_iff.mp hrep3
    simp only [blockSums, sat_bind] at h
    obtain ⟨sums', hsums', h⟩ :=
      rep_zip_addF hsums (.cons h0 (.cons h1 (.cons h2 (.cons h3 .nil)))) h
    exact blockSums_sat (xs := xs)
      (ss := (ss.zip [x0, x1, x2, x3]).map fun x => x.1 + x.2) hsums' hrep4 h
  | [], _, _, _, Q, hsums, hrep, h => by
    cases hrep
    exact ⟨_, hsums, h⟩
  | [_], _, _, _, Q, hsums, hrep, h => by
    obtain ⟨_, _, _, hrep1, rfl⟩ := List.forall₂_cons_left_iff.mp hrep
    cases hrep1
    exact ⟨_, hsums, h⟩
  | [_, _], _, _, _, Q, hsums, hrep, h => by
    obtain ⟨_, _, _, hrep1, rfl⟩ := List.forall₂_cons_left_iff.mp hrep
    obtain ⟨_, _, _, hrep2, rfl⟩ := List.forall₂_cons_left_iff.mp hrep1
    cases hrep2
    exact ⟨_, hsums, h⟩
  | [_, _, _], _, _, _, Q, hsums, hrep, h => by
    obtain ⟨_, _, _, hrep1, rfl⟩ := List.forall₂_cons_left_iff.mp hrep
    obtain ⟨_, _, _, hrep2, rfl⟩ := List.forall₂_cons_left_iff.mp hrep1
    obtain ⟨_, _, _, hrep3, rfl⟩ := List.forall₂_cons_left_iff.mp hrep2
    cases hrep3
    exact ⟨_, hsums, h⟩

private theorem addSums_sat {g : Bool} {sums : List Variable} {ss : List KB}
    (hsums : Rep sums ss) : ∀ {vs : List Variable} {xs : List KB} {Q : List Variable → Prop},
    Rep vs xs → (addSums g sums vs).Sat Q → ∃ ws, Rep ws (addSumsSpec ss xs) ∧ Q ws
  | s0 :: s1 :: s2 :: s3 :: rest, _, Q, hrep, h => by
    obtain ⟨x0, _, h0, hrep1, rfl⟩ := List.forall₂_cons_left_iff.mp hrep
    obtain ⟨x1, _, h1, hrep2, rfl⟩ := List.forall₂_cons_left_iff.mp hrep1
    obtain ⟨x2, _, h2, hrep3, rfl⟩ := List.forall₂_cons_left_iff.mp hrep2
    obtain ⟨x3, xs, h3, hrep4, rfl⟩ := List.forall₂_cons_left_iff.mp hrep3
    simp only [addSums, sat_bind, sat_pure] at h
    obtain ⟨block, hblock, h⟩ :=
      rep_zip_addF (.cons h0 (.cons h1 (.cons h2 (.cons h3 .nil)))) hsums h
    obtain ⟨ws, hws, hQ⟩ := addSums_sat hsums hrep4 h
    exact ⟨block ++ ws, List.rel_append hblock hws, hQ⟩
  | [], _, Q, hrep, h => by
    cases hrep
    exact ⟨[], .nil, h⟩
  | [_], _, Q, hrep, h => by
    obtain ⟨_, _, _, hrep1, rfl⟩ := List.forall₂_cons_left_iff.mp hrep
    cases hrep1
    exact ⟨[], .nil, h⟩
  | [_, _], _, Q, hrep, h => by
    obtain ⟨_, _, _, hrep1, rfl⟩ := List.forall₂_cons_left_iff.mp hrep
    obtain ⟨_, _, _, hrep2, rfl⟩ := List.forall₂_cons_left_iff.mp hrep1
    cases hrep2
    exact ⟨[], .nil, h⟩
  | [_, _, _], _, Q, hrep, h => by
    obtain ⟨_, _, _, hrep1, rfl⟩ := List.forall₂_cons_left_iff.mp hrep
    obtain ⟨_, _, _, hrep2, rfl⟩ := List.forall₂_cons_left_iff.mp hrep1
    obtain ⟨_, _, _, hrep3, rfl⟩ := List.forall₂_cons_left_iff.mp hrep2
    cases hrep3
    exact ⟨[], .nil, h⟩

private theorem externalLinearLayer_sat {g : Bool} {vs : List Variable} {xs : List KB}
    {Q : List Variable → Prop} (hrep : Rep vs xs) (h : (externalLinearLayer g vs).Sat Q) :
    ∃ ws, Rep ws (externalLayer xs) ∧ Q ws := by
  simp only [externalLinearLayer, sat_bind] at h
  obtain ⟨ms, hms, h⟩ := mdsBlocks_sat hrep h
  obtain ⟨sums, hsums, h⟩ := blockSums_sat (List.forall₂_take 4 hms) (List.forall₂_drop 4 hms) h
  exact addSums_sat hsums hms h

private theorem foldlM_addF_sat {g : Bool} {vs : List Variable} {xs : List KB}
    (hrep : Rep vs xs) : ∀ {acc : Variable} {Q : Variable → Prop}, acc.Ok →
    (vs.foldlM (addF g) acc).Sat Q →
    ∃ s : Variable, s.Ok ∧ s.abs = xs.foldl (· + ·) acc.abs ∧ Q s := by
  induction hrep with
  | nil => exact fun hacc h => ⟨_, hacc, rfl, h⟩
  | cons hvx _ ih =>
    intro acc Q hacc h
    simp only [List.foldlM_cons, sat_bind] at h
    obtain ⟨acc', hacc', habs, h⟩ := addF_sat hacc hvx.1 h
    obtain ⟨s, hs, hsabs, hQ⟩ := ih hacc' h
    exact ⟨s, hs, by rw [hsabs, habs, hvx.2, List.foldl_cons], hQ⟩

private theorem const_ok {c : ℕ} (hc : c < KoalaBear.p) :
    (newFConst c).Ok ∧ (newFConst c).abs = (c : KB) :=
  ⟨(newFConst_canon hc).ok, newFConst_abs hc⟩

private theorem diffusionPermuteKb_sat {g : Bool} {vs : List Variable} {xs : List KB}
    {Q : List Variable → Prop} (hrep : Rep vs xs) (h : (diffusionPermuteKb g vs).Sat Q) :
    ∃ ws, Rep ws (internalLayer xs) ∧ Q ws := by
  simp only [diffusionPermuteKb, sat_bind] at h
  obtain ⟨hz, hzabs⟩ := const_ok (c := 0) KoalaBear.p_prime.pos
  obtain ⟨sum, hsum, hsumabs, h⟩ := foldlM_addF_sat hrep hz h
  rw [hzabs, Nat.cast_zero] at hsumabs
  obtain ⟨ws, hws, h⟩ := rep_zip_const (P := fun c => c < KoalaBear.p)
    (F := fun sd => sd.1 * (sd.2 : KB) + sum.abs) (fun v c hv hc Q' h' => by
      simp only [sat_bind] at h'
      obtain ⟨t, ht, htabs, h'⟩ := mulF_sat hv (const_ok hc).1 h'
      obtain ⟨w, hw, hwabs, hQ'⟩ := addF_sat ht hsum h'
      exact ⟨w, hw, by rw [hwabs, htabs, (const_ok hc).2], hQ'⟩) hrep
    (by unfold matInternalDiagM1 KoalaBear.p; decide) h
  obtain ⟨hm, hmabs⟩ := const_ok (c := montyInverse) (by unfold montyInverse KoalaBear.p; decide)
  obtain ⟨ws', hws', hQ⟩ := rep_mapM (F := (· * (montyInverse : KB))) (fun v hv Q' h' => by
    obtain ⟨w, hw, hwabs, hQ'⟩ := mulF_sat hv hm h'
    exact ⟨w, hw, by rw [hwabs, hmabs], hQ'⟩) hws h
  refine ⟨ws', ?_, hQ⟩
  rw [hsumabs] at hws'
  exact hws'

private theorem rc16_lt : ∀ row ∈ rc16, ∀ c ∈ row, c < KoalaBear.p := by
  unfold rc16 KoalaBear.p
  decide

private theorem externalRoundKb_sat {g : Bool} {vs : List Variable} {xs : List KB}
    {rc : List ℕ} {Q : List Variable → Prop} (hrep : Rep vs xs)
    (hrc : ∀ c ∈ rc, c < KoalaBear.p) (h : (externalRoundKb g vs rc).Sat Q) :
    ∃ ws, Rep ws (externalRound xs rc) ∧ Q ws := by
  simp only [externalRoundKb, addRc, sat_bind] at h
  obtain ⟨ws, hws, h⟩ := rep_zip_const (P := fun c => c < KoalaBear.p)
    (F := fun sc => sc.1 + (sc.2 : KB)) (fun v c hv hc Q' h' => by
      obtain ⟨w, hw, hwabs, hQ'⟩ := addF_sat hv (const_ok hc).1 h'
      exact ⟨w, hw, by rw [hwabs, (const_ok hc).2], hQ'⟩) hrep hrc h
  obtain ⟨ws', hws', h⟩ := rep_mapM (F := (· ^ 3)) (fun v hv Q' h' => sboxPKb_sat hv h') hws h
  exact externalLinearLayer_sat hws' h

private theorem internalRoundKb_sat {g : Bool} {vs : List Variable} {xs : List KB}
    {rc : List ℕ} {Q : List Variable → Prop} (hrep : Rep vs xs)
    (hrc : ∀ c ∈ rc, c < KoalaBear.p) (h : (internalRoundKb g vs rc).Sat Q) :
    ∃ ws, Rep ws (internalRound xs rc) ∧ Q ws := by
  cases hrep with
  | nil => simp [internalRoundKb] at h
  | cons hvx hrest =>
    cases rc with
    | nil => simp [internalRoundKb] at h
    | cons c0 rc =>
      simp only [internalRoundKb, sat_bind] at h
      obtain ⟨hc, hcabs⟩ := const_ok (hrc c0 List.mem_cons_self)
      obtain ⟨s, hs, hsabs, h⟩ := addF_sat hvx.1 hc h
      obtain ⟨s', hs', hs'abs, h⟩ := sboxPKb_sat hs h
      exact diffusionPermuteKb_sat (.cons ⟨hs', by rw [hs'abs, hsabs, hvx.2, hcabs]⟩ hrest) h

private theorem foldlM_rounds {f : List Variable → List ℕ → Circ Fr (List Variable)}
    {F : List KB → List ℕ → List KB}
    (hf : ∀ vs xs rc Q, Rep vs xs → (∀ c ∈ rc, c < KoalaBear.p) → (f vs rc).Sat Q →
      ∃ ws, Rep ws (F xs rc) ∧ Q ws) :
    ∀ {rcs : List (List ℕ)} {vs : List Variable} {xs : List KB} {Q : List Variable → Prop},
    (∀ row ∈ rcs, ∀ c ∈ row, c < KoalaBear.p) → Rep vs xs → (rcs.foldlM f vs).Sat Q →
    ∃ ws, Rep ws (rcs.foldl F xs) ∧ Q ws
  | [], _, _, _, _, hrep, h => ⟨_, hrep, h⟩
  | rc :: rcs, _, _, _, hrcs, hrep, h => by
    simp only [List.foldlM_cons, sat_bind] at h
    obtain ⟨ws, hws, h⟩ := hf _ _ _ _ hrep (hrcs rc List.mem_cons_self) h
    exact foldlM_rounds (rcs := rcs) hf
      (fun row hrow => hrcs row (List.mem_cons_of_mem _ hrow)) hws h

/-- The chip computes `permute16`. -/
theorem permuteKb_sat {g : Bool} {vs : List Variable} {xs : List KB}
    {Q : List Variable → Prop} (hrep : Rep vs xs) (h : (permuteKb g vs).Sat Q) :
    ∃ ws, Rep ws (permute16 xs) ∧ Q ws := by
  simp only [permuteKb, sat_bind] at h
  obtain ⟨s1, hs1, h⟩ := externalLinearLayer_sat hrep h
  obtain ⟨s2, hs2, h⟩ := foldlM_rounds (F := externalRound)
    (fun _ _ _ _ hr hc hs => externalRoundKb_sat hr hc hs)
    (fun row hrow => rc16_lt row (List.mem_of_mem_take hrow)) hs1 h
  obtain ⟨s3, hs3, h⟩ := foldlM_rounds (F := internalRound)
    (fun _ _ _ _ hr hc hs => internalRoundKb_sat hr hc hs)
    (fun row hrow => rc16_lt row (List.mem_of_mem_drop (List.mem_of_mem_take hrow))) hs2 h
  exact foldlM_rounds (F := externalRound)
    (fun _ _ _ _ hr hc hs => externalRoundKb_sat hr hc hs)
    (fun row hrow => rc16_lt row (List.mem_of_mem_drop hrow)) hs3 h

end SP1Wrap.Poseidon2KoalaBear
