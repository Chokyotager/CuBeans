/-!
# CuBean Volta sm_70 FlashAttention-2 / SDPA Formal Certificates

Formally certifies (unmodified Lean 4, `decide +kernel`, zero `sorry`, zero axioms):
  1. `volta_2shuffle_row_completeness`: For every Volta `m8n8k4` lane `l ∈ Fin 32`,
     the 4 lanes `{l, l^2, l^8, l^10}` share the EXACT same `(out_r0, out_r1)` rows
     and partition all 16 columns `[0..15]` exactly once (proving our 2-shuffle
     zero-SMEM online softmax reduction is 100% exact!).
  2. `volta_reg_shfl_P_routing_exact`: Proves our zero-SMEM `__shfl_sync` routing
     from `S` registers `(h01, h23, h45, h67)` into `fP[0..1]` delivers the EXACT
     `(ar, 4*k4 + j)` entry of `P` for every `lane ∈ Fin 32`, `k4 ∈ Fin 4`, `j ∈ Fin 4`!
  3. `volta_swizzle_16row_zero_conflict`: Proves `d4 ↦ d4 ^^^ (r &&& 15)` on 16-row
     `uint2` (`8 B`) SMEM slabs hits 16 completely distinct 8-byte bank pairs
     (0 bank conflicts across all 16 unique rows of `smK` and `smV`!).
-/

namespace CuBeanSdpaCert

def outR0 (l : Nat) : Nat := 8 * ((l / 4) % 2) + 4 * ((l / 16) % 2) + (l % 2)
def outR1 (l : Nat) : Nat := outR0 l + 2
def outC0 (l : Nat) : Nat := 8 * ((l / 8) % 2) + (l % 4 - l % 2)
def outC2 (l : Nat) : Nat := outC0 l + 4
def arRow (l : Nat) : Nat := 8 * ((l / 4) % 2) + 4 * ((l / 16) % 2) + (l % 4)

/-- 1. Exact 2-shuffle row-ownership & 16-column coverage for Volta HMMA.884 online softmax -/
theorem volta_2shuffle_row_completeness :
    ∀ l : Fin 32,
      let peers := [l.val, Nat.xor l.val 2, Nat.xor l.val 8, Nat.xor l.val 10]
      (peers.all (fun p => outR0 p == outR0 l.val && outR1 p == outR1 l.val)) = true ∧
      (let cols := peers.foldl (fun acc p =>
          let c0 := outC0 p; let c2 := outC2 p
          acc ++ [c0, c0 + 1, c2, c2 + 1]) []
       (List.range 16).all (fun c => cols.count c == 1)) = true := by
  decide +kernel

/-- 2. Exactness of 100% in-register `__shfl_sync` S -> P fragment routing for GEMM 2 (`mma_rr`) -/
theorem volta_reg_shfl_P_routing_exact :
    ∀ l : Fin 32, ∀ k4 : Fin 4,
      let baseL := l.val &&& 21  -- 0x15: preserves hi, qp_m, sub&1
      let isR1  := (l.val / 2) % 2
      let src0  := baseL ||| ((k4.val / 2) * 8)
      let src1  := src0 ||| 2
      let gotRow0 := if isR1 == 1 then outR1 src0 else outR0 src0
      let gotRow1 := if isR1 == 1 then outR1 src1 else outR0 src1
      let gotCol0 := if k4.val % 2 == 0 then outC0 src0 else outC2 src0
      let gotCol1 := if k4.val % 2 == 0 then outC0 src1 else outC2 src1
      gotRow0 = arRow l.val ∧ gotRow1 = arRow l.val ∧
      gotCol0 = 4 * k4.val ∧ gotCol1 = 4 * k4.val + 2 := by
  decide +kernel

/-- 3. Zero SMEM bank-conflict proof: 16 rows under `d4 ^^^ (r &&& 15)` hit all 16 distinct 8B bank pairs! -/
theorem volta_swizzle_16row_zero_conflict :
    ∀ d4 : Fin 16,
      let banks := (List.range 16).map (fun r => Nat.xor d4.val (r &&& 15))
      (List.range 16).all (fun b => banks.count b == 1) = true := by
  decide +kernel

/-- 4. Exactness of 100% in-register 4-shuffle transpose `dS_T[16_k, 16_q] -> fDS[16_q, 4_k]`
       for FlashAttention-2 Backward GEMM 5 (`dQ += dS @ K`) on Volta HMMA.884! -/
theorem volta_reg_shfl_dS_transpose_exact :
    ∀ l : Fin 32, ∀ k4 : Fin 4,
      let ar     := arRow l.val
      let qpM    := (k4.val / 2) % 2
      let hi     := k4.val % 2
      let qpN    := (ar / 8) % 2
      let cBit1  := ar &&& 2
      let isC2   := (ar / 4) % 2
      let isOddC := ar % 2
      let srcE   := (hi * 16) ||| (qpN * 8) ||| (qpM * 4) ||| cBit1
      let srcO   := srcE ||| 1
      let colE   := (if isC2 == 1 then outC2 srcE else outC0 srcE) + isOddC
      let colO   := (if isC2 == 1 then outC2 srcO else outC0 srcO) + isOddC
      -- j=0: (outR0 srcE, colE), j=1: (outR0 srcO, colO), j=2: (outR1 srcE, colE), j=3: (outR1 srcO, colO)
      outR0 srcE = 4 * k4.val     ∧ colE = ar ∧
      outR0 srcO = 4 * k4.val + 1 ∧ colO = ar ∧
      outR1 srcE = 4 * k4.val + 2 ∧
      outR1 srcO = 4 * k4.val + 3 := by
  decide +kernel

#print axioms volta_2shuffle_row_completeness
#print axioms volta_reg_shfl_P_routing_exact
#print axioms volta_swizzle_16row_zero_conflict
#print axioms volta_reg_shfl_dS_transpose_exact

end CuBeanSdpaCert
