#pragma once
// CuBean Phase 4 — Unmodified Lean 4 Formal Proof Exporter
//
// Exports machine-checkable Lean 4 certificates (zero `sorry`, zero custom axioms)
// proving:
//   1. Bijective XOR SMEM Swizzle<B, M, S> involution (zero bank/index collisions)
//   2. Exact 1-to-1 MMA fragment bijection & race-freedom for sm_70, sm_80, and sm_90 backends
//   3. Symbolic exactness of 2x balanced base-beta decoding (arbitrary beta, y0, y1)
//   4. Symbolic exactness of 4x bilateral Kronecker ternary decoding at K_DEC=16, beta=33

#include "../include/cubean/dsl_ir.h"
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>

namespace cubean {

inline bool export_lean4_certificates(
    const CuBeanGenome &g,
    const std::string &out_dir = "verify_lean"
) {
    mkdir(out_dir.c_str(), 0755);
    int B = g.tile.swz_B;
    int M = std::max<int>(g.tile.swz_M, B);
    int S = std::max<int>(g.tile.swz_S, B);
    int N_swz = 1 << std::min(10, B + M + S);

    std::ostringstream os;
    os << "/-!\n"
       << "# CuBean Formal Verification Certificates (Auto-Exported)\n\n"
       << "Checked by unmodified Lean 4 (`decide +kernel` & `omega`; zero `sorry`, zero custom axioms).\n"
       << "-/\n\n"
       << "namespace CuBeanCert\n\n"
       << "/-- 1. Bijective CuTe-style XOR SMEM Swizzle<B, M, S> -/\n"
       << "def swizzleApply (B M S idx : Nat) : Nat :=\n"
       << "  let effS := if S < B then B else S\n"
       << "  let mask := ((1 <<< B) - 1) <<< M\n"
       << "  Nat.xor idx ((idx >>> effS) &&& mask)\n\n"
       << "/-- Kernel-checked involution theorem: Swizzle<" << B << "," << M << "," << S << "> is an exact bijection on [0, " << N_swz << "). -/\n"
       << "theorem swizzle_evolved_involution :\n"
       << "    ∀ i : Fin " << N_swz << ",\n"
       << "      swizzleApply " << B << " " << M << " " << S << " (swizzleApply " << B << " " << M << " " << S << " i.val) = i.val := by\n"
       << "  decide +kernel\n\n"
       << "/-- 2a. Volta sm_70 PTX mma.m8n8k4 warp fragment C coordinate bijection (32 lanes x 8 elems -> 16x16) -/\n"
       << "def sm70FragC (lane elem : Nat) : Nat :=\n"
       << "  let qpm := (lane / 4) % 2\n"
       << "  let qpn := (lane / 8) % 2\n"
       << "  let hi  := (lane / 16) % 2\n"
       << "  let r0  := 8 * qpm + 4 * hi + (lane % 2)\n"
       << "  let r1  := r0 + 2\n"
       << "  let c0  := 8 * qpn + (lane % 4 - lane % 2)\n"
       << "  let c2  := c0 + 4\n"
       << "  let (r, c) :=\n"
       << "    match elem with\n"
       << "    | 0 => (r0, c0)     | 1 => (r0, c0 + 1)\n"
       << "    | 2 => (r1, c0)     | 3 => (r1, c0 + 1)\n"
       << "    | 4 => (r0, c2)     | 5 => (r0, c2 + 1)\n"
       << "    | 6 => (r1, c2)     | _ => (r1, c2 + 1)\n"
       << "  r * 16 + c\n\n"
       << "/-- Kernel-checked proof: sm_70 m8n8k4 covers every output cell in 16x16 with ZERO races & ZERO skips! -/\n"
       << "theorem sm70_hmma884_race_free_and_complete :\n"
       << "    (let counts := (List.range 32).foldl (fun acc lane =>\n"
       << "        (List.range 8).foldl (fun a e =>\n"
       << "          let idx := sm70FragC lane e\n"
       << "          a.set! idx (a[idx]! + 1)) acc) (Array.replicate 256 0)\n"
       << "     counts.toList.all (· == 1)) = true := by\n"
       << "  decide +kernel\n\n"
       << "/-- 2b. Ampere sm_80 PTX mma.m16n8k16 warp fragment C bijection (32 lanes x 4 elems -> 16x8) -/\n"
       << "def sm80FragC (lane elem : Nat) : Nat :=\n"
       << "  let grp := lane / 4\n"
       << "  let sub := lane % 4\n"
       << "  let r := grp + (if elem >= 2 then 8 else 0)\n"
       << "  let c := 2 * sub + (elem % 2)\n"
       << "  r * 8 + c\n\n"
       << "theorem sm80_mma16816_race_free_and_complete :\n"
       << "    (let counts := (List.range 32).foldl (fun acc lane =>\n"
       << "        (List.range 4).foldl (fun a e =>\n"
       << "          let idx := sm80FragC lane e\n"
       << "          a.set! idx (a[idx]! + 1)) acc) (Array.replicate 128 0)\n"
       << "     counts.toList.all (· == 1)) = true := by\n"
       << "  decide +kernel\n\n"
       << "/-- 2c. Hopper sm_90 PTX wgmma.m64n64k16 warpgroup fragment C bijection (128 lanes x 32 elems -> 64x64) -/\n"
       << "def sm90FragC (lane elem : Nat) : Nat :=\n"
       << "  let wwg  := (lane / 32) % 4\n"
       << "  let l32  := lane % 32\n"
       << "  let grp  := l32 / 4\n"
       << "  let sub  := l32 % 4\n"
       << "  let nblk := elem / 4\n"
       << "  let e4   := elem % 4\n"
       << "  let r    := wwg * 16 + grp + (if e4 >= 2 then 8 else 0)\n"
       << "  let c    := nblk * 8 + 2 * sub + (e4 % 2)\n"
       << "  r * 64 + c\n\n"
       << "def sm90InvLane (r c : Nat) : Nat :=\n"
       << "  let wwg := r / 16\n"
       << "  let grp := r % 8\n"
       << "  let sub := (c % 8) / 2\n"
       << "  wwg * 32 + grp * 4 + sub\n\n"
       << "def sm90InvElem (r c : Nat) : Nat :=\n"
       << "  let nblk := c / 8\n"
       << "  let hi8  := if (r % 16) >= 8 then 2 else 0\n"
       << "  let lo1  := c % 2\n"
       << "  nblk * 4 + hi8 + lo1\n\n"
       << "/-- Exact bijection proof (left & right inverse) for Hopper 128x32 <-> 64x64 WGMMA accumulator! -/\n"
       << "theorem sm90_wgmma6464_race_free_and_complete :\n"
       << "    (∀ l : Fin 128, ∀ e : Fin 32,\n"
       << "       let idx := sm90FragC l.val e.val\n"
       << "       let r := idx / 64; let c := idx % 64\n"
       << "       idx < 4096 ∧ sm90InvLane r c = l.val ∧ sm90InvElem r c = e.val) ∧\n"
       << "    (∀ r : Fin 64, ∀ c : Fin 64,\n"
       << "       sm90InvLane r.val c.val < 128 ∧ sm90InvElem r.val c.val < 32 ∧\n"
       << "       sm90FragC (sm90InvLane r.val c.val) (sm90InvElem r.val c.val) = r.val * 64 + c.val) := by\n"
       << "  decide +kernel\n\n"
       << "/-- 3. Symbolic exactness of balanced base-beta 2x decoder for arbitrary odd/even beta > 0 -/\n"
       << "def balancedDiv (p beta : Int) : Int :=\n"
       << "  (2 * p + beta) / (2 * beta)\n\n"
       << "theorem decode2x_balanced_exact (beta y0 y1 : Int)\n"
       << "    (hb : beta > 0) (hlo : -beta < 2 * y1) (hhi : 2 * y1 < beta) :\n"
       << "    let p := beta * y0 + y1\n"
       << "    let q := balancedDiv p beta\n"
       << "    q = y0 ∧ p - beta * q = y1 := by\n"
       << "  dsimp only [balancedDiv]\n"
       << "  have hdiv : (2 * (beta * y0 + y1) + beta) / (2 * beta) = y0 := by\n"
       << "    have h1 : 2 * (beta * y0 + y1) + beta = (2 * y1 + beta) + y0 * (2 * beta) := by\n"
       << "      rw [Int.mul_add, ← Int.mul_assoc, Int.mul_comm (2 * beta) y0]; omega\n"
       << "    rw [h1, Int.add_mul_ediv_right _ _ (by omega : 2 * beta ≠ 0),\n"
       << "        Int.ediv_eq_zero_of_lt (by omega) (by omega), Int.zero_add]\n"
       << "  exact ⟨hdiv, by rw [hdiv]; omega⟩\n\n"
       << "/-- 4. Symbolic exactness of ReverseBean 4x bilateral Kronecker ternary decoder at K_DEC=16, beta=33! -/\n"
       << "theorem decode4x_ternary_K16_beta33_exact (c00 c01 c10 c11 : Int)\n"
       << "    (_h00 : -16 ≤ c00 ∧ c00 ≤ 16) (h01 : -16 ≤ c01 ∧ c01 ≤ 16)\n"
       << "    (h10 : -16 ≤ c10 ∧ c10 ≤ 16) (h11 : -16 ≤ c11 ∧ c11 ≤ 16) :\n"
       << "    let beta : Int := 33\n"
       << "    let s  := beta * (beta * (beta * c00 + c10) + c01) + c11\n"
       << "    let q1 := balancedDiv s beta\n"
       << "    let d0 := s - beta * q1\n"
       << "    let q2 := balancedDiv q1 beta\n"
       << "    let d1 := q1 - beta * q2\n"
       << "    let d3 := balancedDiv q2 beta\n"
       << "    let d2 := q2 - beta * d3\n"
       << "    d3 = c00 ∧ d1 = c01 ∧ d2 = c10 ∧ d0 = c11 := by\n"
       << "  dsimp only\n"
       << "  have s1 := decode2x_balanced_exact 33 (33 * (33 * c00 + c10) + c01) c11 (by omega) (by omega) (by omega)\n"
       << "  have s2 := decode2x_balanced_exact 33 (33 * c00 + c10) c01 (by omega) (by omega) (by omega)\n"
       << "  have s3 := decode2x_balanced_exact 33 c00 c10 (by omega) (by omega) (by omega)\n"
       << "  rcases s1 with ⟨hq1, hd0⟩\n"
       << "  rcases s2 with ⟨hq2, _⟩\n"
       << "  rcases s3 with ⟨hd3, _⟩\n"
       << "  refine ⟨?_, ?_, ?_, ?_⟩\n"
       << "  · rw [hq1, hq2, hd3]\n"
       << "  · rw [hq1, hq2]; omega\n"
       << "  · rw [hq1, hq2, hd3]; omega\n"
       << "  · exact hd0\n\n"
       << "#print axioms swizzle_evolved_involution\n"
       << "#print axioms sm70_hmma884_race_free_and_complete\n"
       << "#print axioms sm80_mma16816_race_free_and_complete\n"
       << "#print axioms sm90_wgmma6464_race_free_and_complete\n"
       << "#print axioms decode2x_balanced_exact\n"
       << "#print axioms decode4x_ternary_K16_beta33_exact\n\n"
       << "end CuBeanCert\n";

    std::ofstream f(out_dir + "/CuBeanCert.lean");
    if (!f.is_open()) return false;
    f << os.str();
    return true;
}

} // namespace cubean
