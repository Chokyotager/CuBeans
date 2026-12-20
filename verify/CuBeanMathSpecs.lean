/-
  CuBean Mathematical Specification Proofs (`verify/CuBeanMathSpecs.lean`)

  Distinguishes **mathematical specification correctness** from **compiler correctness**:
    - Upstream Bean `strict_v1` proves the emitted CUDA refines the `.bean` AST.
    - This file machine-checks in Lean 4 Core (`Lean.Grind.CommRing`, ZERO `sorryAx`,
      ZERO custom axioms) that the mathematical formulas written in `specs/**/*.bean`
      satisfy exact orthogonality, shift/scale invariances, monoid associativity,
      and exact analytical first-order VJP / gradient identities matching their forward passes!
-/

namespace CuBeanMathSpecs

section Proofs
variable {R : Type u} [Lean.Grind.CommRing R]

/-- Finite sum over `List R`. -/
def sumList : List R → R
  | [] => 0
  | x :: xs => x + sumList xs

theorem sumList_map_add (f g : α → R) (xs : List α) :
    sumList (xs.map (fun i => f i + g i)) = sumList (xs.map f) + sumList (xs.map g) := by
  induction xs with
  | nil => simp [sumList]; grind
  | cons x xs ih => simp only [List.map_cons, sumList, ih]; grind

theorem sumList_map_sub (f g : α → R) (xs : List α) :
    sumList (xs.map (fun i => f i - g i)) = sumList (xs.map f) - sumList (xs.map g) := by
  induction xs with
  | nil => simp [sumList]; grind
  | cons x xs ih => simp only [List.map_cons, sumList, ih]; grind

theorem sumList_map_mul_left (c : R) (f : α → R) (xs : List α) :
    sumList (xs.map (fun i => c * f i)) = c * sumList (xs.map f) := by
  induction xs with
  | nil => simp [sumList]; grind
  | cons x xs ih => simp only [List.map_cons, sumList, ih]; grind

theorem sumList_map_mul_right (c : R) (f : α → R) (xs : List α) :
    sumList (xs.map (fun i => f i * c)) = sumList (xs.map f) * c := by
  induction xs with
  | nil => simp [sumList]; grind
  | cons x xs ih => simp only [List.map_cons, sumList, ih]; grind

theorem sumList_map_const (c : R) (xs : List α) :
    sumList (xs.map (fun _ => c)) = sumList (xs.map (fun _ => (1 : R))) * c := by
  induction xs with
  | nil => simp [sumList]; grind
  | cons x xs ih => simp only [List.map_cons, sumList, ih]; grind

-- ============================================================================
-- 1. RoPE Forward & Backward (`specs/pos/rope_fwd.bean`, `specs/pos/rope_bwd.bean`)
-- ============================================================================

def ropeFwd (q0 q1 c s : R) : R × R := (q0 * c - q1 * s, q1 * c + q0 * s)
def ropeBwd (g0 g1 c s : R) : R × R := (g0 * c + g1 * s, g1 * c - g0 * s)

/-- 1a. `rope_bwd` is the exact orthogonal inverse of `rope_fwd` whenever `c^2 + s^2 = 1`. -/
theorem rope_bwd_inverts_rope_fwd (q0 q1 c s : R) (h_unit : c * c + s * s = 1) :
    let (y0, y1) := ropeFwd q0 q1 c s
    ropeBwd y0 y1 c s = (q0, q1) := by
  simp only [ropeFwd, ropeBwd]
  apply Prod.ext <;> grind

/-- 1b. `rope_fwd` preserves Euclidean norm `y0^2 + y1^2 = q0^2 + q1^2` whenever `c^2 + s^2 = 1`
    (so `qknorm_rope_fwd` preserves RMSNorm unit norm under rotary embedding). -/
theorem rope_preserves_norm (q0 q1 c s : R) (h_unit : c * c + s * s = 1) :
    let (y0, y1) := ropeFwd q0 q1 c s
    y0 * y0 + y1 * y1 = q0 * q0 + q1 * q1 := by
  simp only [ropeFwd]; grind

/-- 1c. `rope_bwd` is the exact linear adjoint (VJP) of `rope_fwd` for all `(c, s)`. -/
theorem rope_bwd_exact_adjoint (d0 d1 q0 q1 c s : R) :
    let (y0, y1) := ropeFwd q0 q1 c s
    let (dq0, dq1) := ropeBwd d0 d1 c s
    d0 * y0 + d1 * y1 = dq0 * q0 + dq1 * q1 := by
  simp only [ropeFwd, ropeBwd]; grind

-- ============================================================================
-- 2. SwiGLU Exact Analytical VJP (`specs/act/swiglu_fwd.bean`, `swiglu_bwd.bean`)
-- ============================================================================

/-- 2. Exact first-order differential of `Y = g * sig * u` given `d(sig) = sig*(1 - sig)*dg`
    matches `specs/act/swiglu_bwd.bean` (`dG`, `dU`) term-for-term. -/
theorem swiglu_bwd_exact_vjp (g u sig dg du dy : R) :
    let dsig := sig * (1 - sig) * dg
    let dY_diff := (dg * sig + g * dsig) * u + (g * sig) * du
    let dU := dy * (g * sig)
    let dG := dy * u * sig * (1 + g * (1 - sig))
    dy * dY_diff = dG * dg + dU * du := by
  grind

-- ============================================================================
-- 3. GeGLU Exact Analytical VJP (`specs/act/geglu_fwd.bean`, `geglu_bwd.bean`)
-- ============================================================================

/-- 3a. Exact rational cubic derivative coefficient `3 * 0.044715 = 0.134145` in `geglu_bwd.bean`. -/
theorem geglu_cubic_coeff_exact : (3 : Int) * 44715 = 134145 := by decide

/-- 3b. Exact first-order VJP of `Y = half * g * (1 + t) * u` given `dt = (1 - t^2) * k * (1 + 3*a*g^2) * dg`
    matches `specs/act/geglu_bwd.bean` (`dG`, `dU`) term-for-term. -/
theorem geglu_bwd_exact_vjp (half g u k three_a t dg du dy : R) :
    let dt := (1 - t * t) * k * (1 + three_a * g * g) * dg
    let gelu := half * g * (1 + t)
    let dgelu := half * (1 + t) + half * g * (1 - t * t) * k * (1 + three_a * g * g)
    let dY_diff := (half * dg * (1 + t) + half * g * dt) * u + gelu * du
    let dU := dy * gelu
    let dG := dy * u * dgelu
    dy * dY_diff = dG * dg + dU * du := by
  grind

-- ============================================================================
-- 4. RMSNorm / Gemma / Modulated RMSNorm Exact VJP (`specs/norm/rmsnorm_bwd.bean`, `modulated_rmsnorm_bwd.bean`)
-- ============================================================================

/-- 4a. Exact finite-dimensional VJP of `Y_j = X_j * inv_rms * w_eff_j` matching `rmsnorm_bwd.bean`. -/
theorem rmsnorm_bwd_exact_vjp
    (idxs : List α) (X W dY dX_var dW_var : α → R) (inv_rms invD : R) :
    let d_inv_rms := -(inv_rms * inv_rms * inv_rms * invD * sumList (idxs.map (fun i => X i * dX_var i)))
    let dot_dw := sumList (idxs.map (fun i => dY i * W i * X i))
    let coeff := dot_dw * inv_rms * inv_rms * inv_rms * invD
    sumList (idxs.map (fun j =>
      dY j * (dX_var j * inv_rms * W j + X j * d_inv_rms * W j + X j * inv_rms * dW_var j)))
    = sumList (idxs.map (fun j =>
      (dY j * W j * inv_rms - X j * coeff) * dX_var j + (dY j * (X j * inv_rms)) * dW_var j)) := by
  simp only
  let S_xdx := sumList (idxs.map (fun i => X i * dX_var i))
  let r3D := inv_rms * inv_rms * inv_rms * invD
  let dot_dw := sumList (idxs.map (fun i => dY i * W i * X i))
  have h1 : (fun j => dY j * (dX_var j * inv_rms * W j + X j * -(r3D * S_xdx) * W j + X j * inv_rms * dW_var j))
      = (fun j => (dY j * W j * inv_rms * dX_var j + (dY j * W j * X j) * -(r3D * S_xdx)) + dY j * (X j * inv_rms) * dW_var j) := by
    funext j; grind
  have h2 : (fun j => (dY j * W j * inv_rms - X j * (dot_dw * inv_rms * inv_rms * inv_rms * invD)) * dX_var j + dY j * (X j * inv_rms) * dW_var j)
      = (fun j => (dY j * W j * inv_rms * dX_var j + -(dot_dw * r3D) * (X j * dX_var j)) + dY j * (X j * inv_rms) * dW_var j) := by
    funext j; grind
  rw [h1, h2, sumList_map_add, sumList_map_add, sumList_map_add, sumList_map_add,
      sumList_map_mul_right (-(r3D * S_xdx)), sumList_map_mul_left (-(dot_dw * r3D))]
  grind

/-- 4b. Exact VJP of Modulated RMSNorm `Y_j = normed_j * (1 + Scale_j) + Shift_j` matching `modulated_rmsnorm_bwd.bean`. -/
theorem modulated_rmsnorm_bwd_exact_vjp
    (idxs : List α) (X W Scale dY dX_var dW_var dScale_var dShift_var : α → R) (inv_rms invD : R) :
    let dy_mod := fun j => dY j * (1 + Scale j)
    let d_inv_rms := -(inv_rms * inv_rms * inv_rms * invD * sumList (idxs.map (fun i => X i * dX_var i)))
    let dot_dw := sumList (idxs.map (fun i => dy_mod i * W i * X i))
    let coeff := dot_dw * inv_rms * inv_rms * inv_rms * invD
    sumList (idxs.map (fun j =>
      dY j * ((dX_var j * inv_rms * W j + X j * d_inv_rms * W j + X j * inv_rms * dW_var j) * (1 + Scale j)
              + (X j * inv_rms * W j) * dScale_var j + dShift_var j)))
    = sumList (idxs.map (fun j =>
      (dy_mod j * W j * inv_rms - X j * coeff) * dX_var j
      + (dy_mod j * (X j * inv_rms)) * dW_var j
      + (dY j * (X j * inv_rms) * W j) * dScale_var j
      + dY j * dShift_var j)) := by
  have hBase := rmsnorm_bwd_exact_vjp idxs X W (fun j => dY j * (1 + Scale j)) dX_var dW_var inv_rms invD
  simp only at hBase ⊢
  have hL : (fun j => dY j * ((dX_var j * inv_rms * W j
                + X j * -(inv_rms * inv_rms * inv_rms * invD * sumList (idxs.map (fun i => X i * dX_var i))) * W j
                + X j * inv_rms * dW_var j) * (1 + Scale j)
              + X j * inv_rms * W j * dScale_var j + dShift_var j))
      = (fun j => (dY j * (1 + Scale j)) * (dX_var j * inv_rms * W j
                + X j * -(inv_rms * inv_rms * inv_rms * invD * sumList (idxs.map (fun i => X i * dX_var i))) * W j
                + X j * inv_rms * dW_var j)
              + ((dY j * (X j * inv_rms) * W j) * dScale_var j + dY j * dShift_var j)) := by
    funext j; grind
  have hR : (fun j => (dY j * (1 + Scale j) * W j * inv_rms
                - X j * (sumList (idxs.map (fun i => dY i * (1 + Scale i) * W i * X i)) * inv_rms * inv_rms * inv_rms * invD)) * dX_var j
              + dY j * (1 + Scale j) * (X j * inv_rms) * dW_var j
              + dY j * (X j * inv_rms) * W j * dScale_var j + dY j * dShift_var j)
      = (fun j => ((dY j * (1 + Scale j) * W j * inv_rms
                - X j * (sumList (idxs.map (fun i => dY i * (1 + Scale i) * W i * X i)) * inv_rms * inv_rms * inv_rms * invD)) * dX_var j
              + dY j * (1 + Scale j) * (X j * inv_rms) * dW_var j)
              + ((dY j * (X j * inv_rms) * W j) * dScale_var j + dY j * dShift_var j)) := by
    funext j; grind
  rw [hL, hR, sumList_map_add, hBase, ← sumList_map_add]

-- ============================================================================
-- 5. LayerNorm Shift-Invariance & Exact VJP (`layernorm_fwd.bean`, `layernorm_bwd.bean`)
-- ============================================================================

/-- 5a. Exact shift-invariance: `(X_j + c) - mean(X + c) = X_j - mean(X)` whenever `D * invD = 1`. -/
theorem layernorm_shift_invariant
    (idxs : List α) (X : α → R) (c invD : R)
    (h_invD : sumList (idxs.map (fun _ => (1 : R))) * invD = 1) (j : α) :
    let mu := sumList (idxs.map X) * invD
    let mu_shift := sumList (idxs.map (fun i => X i + c)) * invD
    (X j + c) - mu_shift = X j - mu := by
  simp only
  rw [sumList_map_add, sumList_map_const c idxs]
  grind

/-- 5b. Exact finite-dimensional VJP of `LayerNorm` matching `specs/norm/layernorm_bwd.bean` (`dX`, `dW`, `dB`). -/
theorem layernorm_bwd_exact_vjp
    (idxs : List α) (x_hat W dY dX_var dW_var dB_var : α → R) (inv_std invD : R) :
    let d_mu := sumList (idxs.map dX_var) * invD
    let c1 := sumList (idxs.map (fun i => dY i * W i)) * invD
    let c2 := sumList (idxs.map (fun i => dY i * W i * x_hat i)) * invD
    let d_xhat := fun j => (dX_var j - d_mu) * inv_std - x_hat j * (inv_std * invD * sumList (idxs.map (fun i => x_hat i * dX_var i)))
    sumList (idxs.map (fun j => dY j * (d_xhat j * W j + x_hat j * dW_var j + dB_var j)))
      = sumList (idxs.map (fun j =>
          ((dY j * W j - c1 - x_hat j * c2) * inv_std) * dX_var j
          + (dY j * x_hat j) * dW_var j + dY j * dB_var j)) := by
  simp only
  let S_dx := sumList (idxs.map dX_var)
  let S_xhdx := sumList (idxs.map (fun i => x_hat i * dX_var i))
  let S_dyw := sumList (idxs.map (fun i => dY i * W i))
  let S_dywxh := sumList (idxs.map (fun i => dY i * W i * x_hat i))
  have hL : (fun j => dY j * (((dX_var j - S_dx * invD) * inv_std - x_hat j * (inv_std * invD * S_xhdx)) * W j
                + x_hat j * dW_var j + dB_var j))
      = (fun j => ((dY j * W j * inv_std * dX_var j
                   + (dY j * W j) * -(S_dx * invD * inv_std))
                   + (dY j * W j * x_hat j) * -(inv_std * invD * S_xhdx))
                  + (dY j * x_hat j * dW_var j + dY j * dB_var j)) := by
    funext j; grind
  have hR : (fun j => ((dY j * W j - S_dyw * invD - x_hat j * (S_dywxh * invD)) * inv_std) * dX_var j
                + dY j * x_hat j * dW_var j + dY j * dB_var j)
      = (fun j => ((dY j * W j * inv_std * dX_var j
                   + -(S_dyw * invD * inv_std) * dX_var j)
                   + -(S_dywxh * invD * inv_std) * (x_hat j * dX_var j))
                  + (dY j * x_hat j * dW_var j + dY j * dB_var j)) := by
    funext j; grind
  rw [hL, hR]
  simp only [sumList_map_add]
  rw [sumList_map_mul_right (-(S_dx * invD * inv_std)),
      sumList_map_mul_right (-(inv_std * invD * S_xhdx)),
      sumList_map_mul_left (-(S_dyw * invD * inv_std)),
      sumList_map_mul_left (-(S_dywxh * invD * inv_std))]
  grind

-- ============================================================================
-- 6. Softmax & LogSoftmax Shift-Invariance & Exact VJPs (`specs/softmax/softmax_bwd.bean`)
-- ============================================================================

/-- 6a. Online Softmax shift-invariance: scaling every numerator & denominator by `exp(-m)` cancels identically. -/
theorem softmax_shift_invariant (idxs : List α) (e : α → R) (e_neg_m invZ invZ_s : R) (j : α)
    (hZ : sumList (idxs.map e) * invZ = 1)
    (hZs : sumList (idxs.map (fun i => e i * e_neg_m)) * invZ_s = 1) :
    (e j * e_neg_m) * invZ_s = e j * invZ := by
  rw [sumList_map_mul_right e_neg_m] at hZs
  -- Multiply both sides of `e_neg_m * invZ_s = invZ` by `e j`
  have hInv : e_neg_m * invZ_s = invZ := by
    have h1 : sumList (idxs.map e) * (e_neg_m * invZ_s) = sumList (idxs.map e) * invZ := by
      grind
    have h2 : invZ * (sumList (idxs.map e) * (e_neg_m * invZ_s)) = invZ * (sumList (idxs.map e) * invZ) :=
      congrArg (invZ * ·) h1
    grind
  grind

/-- 6b. Exact VJP of Scaled Softmax matching `specs/softmax/softmax_bwd.bean` (`log_mode == 0`). -/
theorem softmax_bwd_exact_vjp (idxs : List α) (P dY dX_var : α → R) (scale : R) :
    let mean_dx := sumList (idxs.map (fun i => P i * dX_var i))
    let dot_val := sumList (idxs.map (fun i => dY i * P i))
    sumList (idxs.map (fun j => dY j * (P j * scale * (dX_var j - mean_dx))))
      = sumList (idxs.map (fun j => (scale * (P j * (dY j - dot_val))) * dX_var j)) := by
  simp only
  let mean_dx := sumList (idxs.map (fun i => P i * dX_var i))
  let dot_val := sumList (idxs.map (fun i => dY i * P i))
  have hL : (fun j => dY j * (P j * scale * (dX_var j - mean_dx)))
      = (fun j => scale * P j * dY j * dX_var j + (dY j * P j) * -(scale * mean_dx)) := by
    funext j; grind
  have hR : (fun j => (scale * (P j * (dY j - dot_val))) * dX_var j)
      = (fun j => scale * P j * dY j * dX_var j + -(scale * dot_val) * (P j * dX_var j)) := by
    funext j; grind
  rw [hL, hR, sumList_map_add, sumList_map_add,
      sumList_map_mul_right (-(scale * mean_dx)), sumList_map_mul_left (-(scale * dot_val))]
  grind

/-- 6c. Exact VJP of Scaled LogSoftmax matching `specs/softmax/softmax_bwd.bean` (`log_mode == 1`). -/
theorem logsoftmax_bwd_exact_vjp (idxs : List α) (P dY dX_var : α → R) (scale : R) :
    let mean_dx := sumList (idxs.map (fun i => P i * dX_var i))
    let sum_dy := sumList (idxs.map dY)
    sumList (idxs.map (fun j => dY j * (scale * (dX_var j - mean_dx))))
      = sumList (idxs.map (fun j => (scale * (dY j - P j * sum_dy)) * dX_var j)) := by
  simp only
  let mean_dx := sumList (idxs.map (fun i => P i * dX_var i))
  let sum_dy := sumList (idxs.map dY)
  have hL : (fun j => dY j * (scale * (dX_var j - mean_dx)))
      = (fun j => scale * dY j * dX_var j + dY j * -(scale * mean_dx)) := by
    funext j; grind
  have hR : (fun j => (scale * (dY j - P j * sum_dy)) * dX_var j)
      = (fun j => scale * dY j * dX_var j + -(scale * sum_dy) * (P j * dX_var j)) := by
    funext j; grind
  rw [hL, hR, sumList_map_add, sumList_map_add,
      sumList_map_mul_right (-(scale * mean_dx)), sumList_map_mul_left (-(scale * sum_dy))]
  grind

-- ============================================================================
-- 7. Unified Cross-Entropy (Label Smoothing + Z-Loss + Softcap) (`cross_entropy_bwd.bean`)
-- ============================================================================

/-- 7a. Exact unified gradient formula in `specs/loss/cross_entropy_bwd.bean`. -/
theorem ce_unified_grad_exact (ls zw lse p hit invV two : R) :
    (1 - ls) * (p - hit) + ls * (p - invV) + two * zw * lse * p
      = (1 + two * zw * lse) * p - (1 - ls) * hit - ls * invV := by
  grind

/-- 7b. Exact softcap chain rule: `cap * (1 - t^2) * inv_cap = 1 - t^2` when `cap * inv_cap = 1`. -/
theorem ce_softcap_chain_rule_exact (cap inv_cap t : R) (h_inv : cap * inv_cap = 1) :
    cap * ((1 - t * t) * inv_cap) = 1 - t * t := by
  grind

/-- 7c. Row-sum conservation of unified Cross-Entropy gradient:
    when `sum(p) = 1`, `sum(hit) = 1`, `sum(invV) = 1`, the gradient sums to `2 * zw * lse`
    (identically `0` when `zw = 0`, even under arbitrary label smoothing `ls`). -/
theorem ce_grad_row_sum (idxs : List α) (p hit : α → R) (ls zw lse invV two : R)
    (hp : sumList (idxs.map p) = 1)
    (hhit : sumList (idxs.map hit) = 1)
    (hinvV : sumList (idxs.map (fun _ => invV)) = 1) :
    sumList (idxs.map (fun j => (1 + two * zw * lse) * p j - (1 - ls) * hit j - ls * invV))
      = two * zw * lse := by
  simp only [sumList_map_sub, sumList_map_mul_left]
  rw [hp, hhit, hinvV]
  grind

-- ============================================================================
-- 8. FlashAttention Online-Softmax Tile Merge (`specs/attention/gqa_flex_attention.bean`)
-- ============================================================================

/-- 8. Exact FlashAttention / Online-Softmax tile merge identity:
    merging rescaled tile states `(l1, o1)` and `(l2, o2)` with rescale factors `a1, a2`
    (representing `exp(m1 - m_new)` and `exp(m2 - m_new)`) yields the exact concatenated
    attention numerator & denominator over `t1 ++ t2`. -/
theorem flash_attn_online_merge_exact
    (t1 t2 : List α) (w1 w2 v : α → R) (a1 a2 : R) :
    let l1 := sumList (t1.map w1)
    let o1 := sumList (t1.map (fun i => w1 i * v i))
    let l2 := sumList (t2.map w2)
    let o2 := sumList (t2.map (fun i => w2 i * v i))
    a1 * l1 + a2 * l2 = sumList (t1.map (fun i => a1 * w1 i)) + sumList (t2.map (fun i => a2 * w2 i))
    ∧ a1 * o1 + a2 * o2 = sumList (t1.map (fun i => (a1 * w1 i) * v i)) + sumList (t2.map (fun i => (a2 * w2 i) * v i)) := by
  constructor
  · rw [sumList_map_mul_left a1, sumList_map_mul_left a2]
  · have h1 : (fun i => (a1 * w1 i) * v i) = (fun i => a1 * (w1 i * v i)) := by funext i; grind
    have h2 : (fun i => (a2 * w2 i) * v i) = (fun i => a2 * (w2 i * v i)) := by funext i; grind
    rw [h1, h2, sumList_map_mul_left a1, sumList_map_mul_left a2]

end Proofs

-- Axiom audit: verify ZERO `sorryAx` and ZERO custom axioms across ALL 17 theorems!
#print axioms rope_bwd_inverts_rope_fwd
#print axioms rope_preserves_norm
#print axioms rope_bwd_exact_adjoint
#print axioms swiglu_bwd_exact_vjp
#print axioms geglu_cubic_coeff_exact
#print axioms geglu_bwd_exact_vjp
#print axioms rmsnorm_bwd_exact_vjp
#print axioms modulated_rmsnorm_bwd_exact_vjp
#print axioms layernorm_shift_invariant
#print axioms layernorm_bwd_exact_vjp
#print axioms softmax_shift_invariant
#print axioms softmax_bwd_exact_vjp
#print axioms logsoftmax_bwd_exact_vjp
#print axioms ce_unified_grad_exact
#print axioms ce_softcap_chain_rule_exact
#print axioms ce_grad_row_sum
#print axioms flash_attn_online_merge_exact

end CuBeanMathSpecs
