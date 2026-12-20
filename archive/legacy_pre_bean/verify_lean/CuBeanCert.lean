/-!
# CuBean Formal Verification Certificates (Auto-Exported)

Checked by unmodified Lean 4 (`decide +kernel` & `omega`; zero `sorry`, zero custom axioms).
-/

namespace CuBeanCert

/-- 1. Bijective CuTe-style XOR SMEM Swizzle<B, M, S> -/
def swizzleApply (B M S idx : Nat) : Nat :=
  let effS := if S < B then B else S
  let mask := ((1 <<< B) - 1) <<< M
  Nat.xor idx ((idx >>> effS) &&& mask)

/-- Kernel-checked involution theorem: Swizzle<3,3,3> is an exact bijection on [0, 512). -/
theorem swizzle_evolved_involution :
    ∀ i : Fin 512,
      swizzleApply 3 3 3 (swizzleApply 3 3 3 i.val) = i.val := by
  decide +kernel

/-- 2a. Volta sm_70 PTX mma.m8n8k4 warp fragment C coordinate bijection (32 lanes x 8 elems -> 16x16) -/
def sm70FragC (lane elem : Nat) : Nat :=
  let qpm := (lane / 4) % 2
  let qpn := (lane / 8) % 2
  let hi  := (lane / 16) % 2
  let r0  := 8 * qpm + 4 * hi + (lane % 2)
  let r1  := r0 + 2
  let c0  := 8 * qpn + (lane % 4 - lane % 2)
  let c2  := c0 + 4
  let (r, c) :=
    match elem with
    | 0 => (r0, c0)     | 1 => (r0, c0 + 1)
    | 2 => (r1, c0)     | 3 => (r1, c0 + 1)
    | 4 => (r0, c2)     | 5 => (r0, c2 + 1)
    | 6 => (r1, c2)     | _ => (r1, c2 + 1)
  r * 16 + c

/-- Kernel-checked proof: sm_70 m8n8k4 covers every output cell in 16x16 with ZERO races & ZERO skips! -/
theorem sm70_hmma884_race_free_and_complete :
    (let counts := (List.range 32).foldl (fun acc lane =>
        (List.range 8).foldl (fun a e =>
          let idx := sm70FragC lane e
          a.set! idx (a[idx]! + 1)) acc) (Array.replicate 256 0)
     counts.toList.all (· == 1)) = true := by
  decide +kernel

/-- 2b. Ampere sm_80 PTX mma.m16n8k16 warp fragment C bijection (32 lanes x 4 elems -> 16x8) -/
def sm80FragC (lane elem : Nat) : Nat :=
  let grp := lane / 4
  let sub := lane % 4
  let r := grp + (if elem >= 2 then 8 else 0)
  let c := 2 * sub + (elem % 2)
  r * 8 + c

theorem sm80_mma16816_race_free_and_complete :
    (let counts := (List.range 32).foldl (fun acc lane =>
        (List.range 4).foldl (fun a e =>
          let idx := sm80FragC lane e
          a.set! idx (a[idx]! + 1)) acc) (Array.replicate 128 0)
     counts.toList.all (· == 1)) = true := by
  decide +kernel

/-- 2c. Hopper sm_90 PTX wgmma.m64n64k16 warpgroup fragment C bijection (128 lanes x 32 elems -> 64x64) -/
def sm90FragC (lane elem : Nat) : Nat :=
  let wwg  := (lane / 32) % 4
  let l32  := lane % 32
  let grp  := l32 / 4
  let sub  := l32 % 4
  let nblk := elem / 4
  let e4   := elem % 4
  let r    := wwg * 16 + grp + (if e4 >= 2 then 8 else 0)
  let c    := nblk * 8 + 2 * sub + (e4 % 2)
  r * 64 + c

def sm90InvLane (r c : Nat) : Nat :=
  let wwg := r / 16
  let grp := r % 8
  let sub := (c % 8) / 2
  wwg * 32 + grp * 4 + sub

def sm90InvElem (r c : Nat) : Nat :=
  let nblk := c / 8
  let hi8  := if (r % 16) >= 8 then 2 else 0
  let lo1  := c % 2
  nblk * 4 + hi8 + lo1

/-- Exact bijection proof (left & right inverse) for Hopper 128x32 <-> 64x64 WGMMA accumulator! -/
theorem sm90_wgmma6464_race_free_and_complete :
    (∀ l : Fin 128, ∀ e : Fin 32,
       let idx := sm90FragC l.val e.val
       let r := idx / 64; let c := idx % 64
       idx < 4096 ∧ sm90InvLane r c = l.val ∧ sm90InvElem r c = e.val) ∧
    (∀ r : Fin 64, ∀ c : Fin 64,
       sm90InvLane r.val c.val < 128 ∧ sm90InvElem r.val c.val < 32 ∧
       sm90FragC (sm90InvLane r.val c.val) (sm90InvElem r.val c.val) = r.val * 64 + c.val) := by
  decide +kernel

/-- 3. Symbolic exactness of balanced base-beta 2x decoder for arbitrary odd/even beta > 0 -/
def balancedDiv (p beta : Int) : Int :=
  (2 * p + beta) / (2 * beta)

theorem decode2x_balanced_exact (beta y0 y1 : Int)
    (hb : beta > 0) (hlo : -beta < 2 * y1) (hhi : 2 * y1 < beta) :
    let p := beta * y0 + y1
    let q := balancedDiv p beta
    q = y0 ∧ p - beta * q = y1 := by
  dsimp only [balancedDiv]
  have hdiv : (2 * (beta * y0 + y1) + beta) / (2 * beta) = y0 := by
    have h1 : 2 * (beta * y0 + y1) + beta = (2 * y1 + beta) + y0 * (2 * beta) := by
      rw [Int.mul_add, ← Int.mul_assoc, Int.mul_comm (2 * beta) y0]; omega
    rw [h1, Int.add_mul_ediv_right _ _ (by omega : 2 * beta ≠ 0),
        Int.ediv_eq_zero_of_lt (by omega) (by omega), Int.zero_add]
  exact ⟨hdiv, by rw [hdiv]; omega⟩

/-- 4. Symbolic exactness of ReverseBean 4x bilateral Kronecker ternary decoder at K_DEC=16, beta=33! -/
theorem decode4x_ternary_K16_beta33_exact (c00 c01 c10 c11 : Int)
    (_h00 : -16 ≤ c00 ∧ c00 ≤ 16) (h01 : -16 ≤ c01 ∧ c01 ≤ 16)
    (h10 : -16 ≤ c10 ∧ c10 ≤ 16) (h11 : -16 ≤ c11 ∧ c11 ≤ 16) :
    let beta : Int := 33
    let s  := beta * (beta * (beta * c00 + c10) + c01) + c11
    let q1 := balancedDiv s beta
    let d0 := s - beta * q1
    let q2 := balancedDiv q1 beta
    let d1 := q1 - beta * q2
    let d3 := balancedDiv q2 beta
    let d2 := q2 - beta * d3
    d3 = c00 ∧ d1 = c01 ∧ d2 = c10 ∧ d0 = c11 := by
  dsimp only
  have s1 := decode2x_balanced_exact 33 (33 * (33 * c00 + c10) + c01) c11 (by omega) (by omega) (by omega)
  have s2 := decode2x_balanced_exact 33 (33 * c00 + c10) c01 (by omega) (by omega) (by omega)
  have s3 := decode2x_balanced_exact 33 c00 c10 (by omega) (by omega) (by omega)
  rcases s1 with ⟨hq1, hd0⟩
  rcases s2 with ⟨hq2, _⟩
  rcases s3 with ⟨hd3, _⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hq1, hq2, hd3]
  · rw [hq1, hq2]; omega
  · rw [hq1, hq2, hd3]; omega
  · exact hd0

#print axioms swizzle_evolved_involution
#print axioms sm70_hmma884_race_free_and_complete
#print axioms sm80_mma16816_race_free_and_complete
#print axioms sm90_wgmma6464_race_free_and_complete
#print axioms decode2x_balanced_exact
#print axioms decode4x_ternary_K16_beta33_exact

end CuBeanCert
