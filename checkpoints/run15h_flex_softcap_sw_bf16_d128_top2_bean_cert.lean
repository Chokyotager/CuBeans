import Bean

/-!
# Auto-Generated Bean Formal Certificate: `flex_softcap_sw_bf16` (target=cuda)
Executable KernelIR fingerprint: `d1ffb6de4b62d9c6`

ALL safety, synchronization, SMEM injectivity, swizzle, bank-conflict, bounds,
and precision obligations below are derived directly from executable `KernelIR`.
Checked by unmodified Lean 4 (zero `sorry`, zero custom axioms).
-/

namespace BeanFlexCert_flex_softcap_sw_bf16_D128
open Bean

/-- Exact algebraic AST expressions lowered into this executable KernelIR. -/
def kernelOutputs : List (String × BeanExpr) := [
  ("fold_f0", (.fold "OnlineSoftmax(D)" "N" (.pair (.unop "lift_lse" (.mask (.binop "&&" (.binop "<=" (.var "kv") (.var "q")) (.binop "<" (.unop "f32" (.binop "-" (.var "q") (.var "kv"))) (.var "window"))) (.binop "*" (.var "softcap") (.unop "tanh" (.binop "/" (.binop "*" (.dot "Q" "K" "D") (.var "scale")) (.var "softcap")))) (.unop "-" (.lit "1000000000.0")))) (.load1 "V" (.var "kv"))))),
  ("O", (.binop "/" (.load1 "O_vec" (.var "d")) (.var "fold_f0_l")))
]
def kernelFingerprint : String := "d1ffb6de4b62d9c6"

def derivedPrecisionSteps : List LoweringStep := [
  { passName := "tc_mma_bf16", kind := .precisionRefining "Tensor Core mma.sync.m16n8k16 uses bf16 inputs with f32 accum" },
  { passName := "store_bf16", kind := .precisionRefining "Mixed-precision store narrows f32 to bf16" }
]
theorem precision_audit_exact :
    precisionAuditSites derivedPrecisionSteps = [("tc_mma_bf16", "Tensor Core mma.sync.m16n8k16 uses bf16 inputs with f32 accum"), ("store_bf16", "Mixed-precision store narrows f32 to bf16")] := by
  decide

theorem fold_online_softmax_chunk_equiv_0 {R : Type} [ExpField R] (pairs : List (R × R)) :
    chunkFoldM (ExpField.onlineSoftmaxMonoid R) 32 (by omega) pairs =
    foldM (ExpField.onlineSoftmaxMonoid R) pairs :=
  chunkFold_eq_fold (ExpField.onlineSoftmaxMonoid R) 32 (by omega) pairs

theorem tiled_dot_equiv_0 {R : Type} [ExpField R] (prods : List R) :
    chunkFoldM (ExpField.sumMonoid R) 16 (by omega) prods =
    foldM (ExpField.sumMonoid R) prods :=
  ExpField.tiled_dot_eq_naive 16 (by omega) prods

/-- Derived directly from every KEarlyReturn / KIf / KCtaBarrier / KWarpReduce in KernelIR. -/
def derivedSyncTrace : List SyncOp := [.ctaBarrier, (.warpShuffle 0xFFFFFFFF), .ctaBarrier, (.warpShuffle 0xFFFFFFFF), .ctaBarrier]
theorem deadlock_free : checkDeadlockFree derivedSyncTrace = true := by
  decide +kernel

/-- Symbolic cooperative G2S write injectivity for `smK` (128 threads, 512 elems): zero WAW races. -/
theorem smem_g2s_injective_0 (tid1 tid2 k1 k2 : Nat)
    (h1 : tid1 < 128) (h2 : tid2 < 128)
    (heq : tid1 + k1 * 128 = tid2 + k2 * 128) :
    tid1 = tid2 ∧ k1 = k2 :=
  g2s_strided_injective 128 tid1 tid2 k1 k2 h1 h2 heq

def pipeSpec_0 : SmemPipelineSpec := {
  stages := 2, threadsPerCta := 128,
  arriveCount := 128, waitDepth := 1,
  coopThreads := 128
}
theorem smem_pipeline_safe_0 : checkSmemPipelineSafe pipeSpec_0 = true := by
  decide +kernel

theorem smem_epoch_disjoint_0 (t1 t2 : Nat) (hlt : t1 < t2)
    (hsame : t1 % 2 = t2 % 2) : t1 + 2 ≤ t2 :=
  smem_ring_epoch_disjoint 2 t1 t2 (by omega) hlt hsame

/-- Symbolic cooperative G2S write injectivity for `smV` (128 threads, 512 elems): zero WAW races. -/
theorem smem_g2s_injective_1 (tid1 tid2 k1 k2 : Nat)
    (h1 : tid1 < 128) (h2 : tid2 < 128)
    (heq : tid1 + k1 * 128 = tid2 + k2 * 128) :
    tid1 = tid2 ∧ k1 = k2 :=
  g2s_strided_injective 128 tid1 tid2 k1 k2 h1 h2 heq

def pipeSpec_1 : SmemPipelineSpec := {
  stages := 2, threadsPerCta := 128,
  arriveCount := 128, waitDepth := 1,
  coopThreads := 128
}
theorem smem_pipeline_safe_1 : checkSmemPipelineSafe pipeSpec_1 = true := by
  decide +kernel

theorem smem_epoch_disjoint_1 (t1 t2 : Nat) (hlt : t1 < t2)
    (hsame : t1 % 2 = t2 % 2) : t1 + 2 ≤ t2 :=
  smem_ring_epoch_disjoint 2 t1 t2 (by omega) hlt hsame

/-- Swizzle<3,0,4> on `smK` (slab=512, width=16B). -/
def swz_0 : Swizzle := { B := 3, M := 0, S := 4, hSB := by omega }
theorem swizzle_boundary_aligned_0 : swizzleBoundaryAligned swz_0 512 := by
  unfold swizzleBoundaryAligned swz_0; decide

theorem swizzle_closed_and_involution_0 : checkSwizzleClosedAndInvolution swz_0 512 = true := by
  decide +kernel

def bankConflictFree_0 : Bool :=
  (List.range 16).all fun kk =>
    checkPhaseBankConflictFree (fun lane =>
      let vc := lane % 8
      let idx := swz_0.apply (vc * 16 + kk)
      idx * 16) 16 [List.range 8]
theorem smem_phase_bank_audit_0 : bankConflictFree_0 = true := by
  decide +kernel

/-- Swizzle<3,0,4> on `smV` (slab=512, width=16B). -/
def swz_1 : Swizzle := { B := 3, M := 0, S := 4, hSB := by omega }
theorem swizzle_boundary_aligned_1 : swizzleBoundaryAligned swz_1 512 := by
  unfold swizzleBoundaryAligned swz_1; decide

theorem swizzle_closed_and_involution_1 : checkSwizzleClosedAndInvolution swz_1 512 = true := by
  decide +kernel

def bankConflictFree_1 : Bool :=
  (List.range 16).all fun kk =>
    checkPhaseBankConflictFree (fun lane =>
      let vc := lane % 8
      let idx := swz_1.apply (vc * 16 + kk)
      idx * 16) 16 [List.range 8]
theorem smem_phase_bank_audit_1 : bankConflictFree_1 = true := by
  decide +kernel

theorem output_coverage_bijective_0 :
    checkFragBijection 32 4 16 8 (fun lane s => (lane / 4 + (s / 2) * 8, (lane % 4) * 2 + (s % 2))) = true := by
  decide +kernel

theorem scalar_access_safe (baseByte idx limit : Nat)
    (hBase : baseByte % 4 = 0) (hBound : idx < limit)
    (hNoOv : baseByte + limit * 4 < (1 <<< 64)) :
    vecAccessSafe baseByte idx 1 4 limit :=
  scalarAccessSafe baseByte idx 4 limit (by omega) hBase hBound hNoOv

theorem vec2_access_safe (baseByte k limit : Nat)
    (hBase : baseByte % 8 = 0) (hTail : k * 2 + 2 ≤ limit)
    (hNoOv : baseByte + limit * 4 < (1 <<< 64)) :
    vecAccessSafe baseByte (k * 2) 2 4 limit :=
  vecAccessSafe_of_aligned_stride baseByte k 2 4 limit (by omega) (by omega) hBase hTail hNoOv

#print axioms precision_audit_exact
#print axioms fold_online_softmax_chunk_equiv_0
#print axioms tiled_dot_equiv_0
#print axioms deadlock_free
#print axioms smem_g2s_injective_0
#print axioms smem_pipeline_safe_0
#print axioms smem_epoch_disjoint_0
#print axioms smem_g2s_injective_1
#print axioms smem_pipeline_safe_1
#print axioms smem_epoch_disjoint_1
#print axioms swizzle_boundary_aligned_0
#print axioms swizzle_closed_and_involution_0
#print axioms smem_phase_bank_audit_0
#print axioms swizzle_boundary_aligned_1
#print axioms swizzle_closed_and_involution_1
#print axioms smem_phase_bank_audit_1
#print axioms output_coverage_bijective_0
#print axioms scalar_access_safe
#print axioms vec2_access_safe

end BeanFlexCert_flex_softcap_sw_bf16_D128
