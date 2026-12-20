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

-- ============================================================================
-- 9. Generalized FlexAttention Backward (`attn_bwd_preprocess`, `gqa_flex_attn_bwd_{dq,dk,dv}`, `gqa_grad_reduce`)
-- ============================================================================

theorem sumList_swap (xs : List α) (ys : List β) (f : α → β → R) :
    sumList (xs.map (fun i => sumList (ys.map (fun j => f i j))))
      = sumList (ys.map (fun j => sumList (xs.map (fun i => f i j)))) := by
  induction xs with
  | nil =>
    induction ys with
    | nil => simp [sumList]
    | cons y ys ihy => simp only [List.map_nil, List.map_cons, sumList] at ihy ⊢; rw [← ihy]; grind
  | cons x xs ih =>
    simp only [List.map_cons, sumList, ih]
    rw [← sumList_map_add]

/-- 9a. Exact Attention Backward VJP (`attn_bwd_preprocess` + `dS = P*(dO·V^T - Delta)` + `dV = P*dO`):
    Given `O_d = sum_j P_j * V_{j,d}` and softmax differential `dP_j = P_j * (dS_var_j - sum_k P_k * dS_var_k)`,
    proves `sum_d dO_d * (sum_j (dP_j * V_{j,d} + P_j * dV_var_{j,d}))` equals
    `sum_j (P_j * (sum_d dO_d * V_{j,d} - Delta)) * dS_var_j + sum_j sum_d (P_j * dO_d) * dV_var_{j,d}`
    where `Delta = sum_d dO_d * O_d` (`attn_bwd_preprocess.bean`). -/
theorem attn_bwd_exact_vjp
    (ks : List α) (ds : List β)
    (P dS_var : α → R) (dO : β → R) (V dV_var : α → β → R) :
    let mean_ds := sumList (ks.map (fun k => P k * dS_var k))
    let O := fun d => sumList (ks.map (fun j => P j * V j d))
    let Delta := sumList (ds.map (fun d => dO d * O d))
    let dP_dot := fun j => sumList (ds.map (fun d => dO d * V j d))
    sumList (ds.map (fun d => dO d * sumList (ks.map (fun j => P j * (dS_var j - mean_ds) * V j d + P j * dV_var j d))))
      = sumList (ks.map (fun j => (P j * (dP_dot j - Delta)) * dS_var j))
        + sumList (ks.map (fun j => sumList (ds.map (fun d => (P j * dO d) * dV_var j d)))) := by
  simp only
  let mean_ds := sumList (ks.map (fun k => P k * dS_var k))
  let Delta := sumList (ds.map (fun d => dO d * sumList (ks.map (fun j => P j * V j d))))
  have hDelta : Delta = sumList (ks.map (fun j => P j * sumList (ds.map (fun d => dO d * V j d)))) := by
    dsimp only [Delta]
    have h1 : (fun d => dO d * sumList (ks.map (fun j => P j * V j d)))
        = (fun d => sumList (ks.map (fun j => dO d * (P j * V j d)))) := by
      funext d; rw [← sumList_map_mul_left (dO d)]
    rw [h1, sumList_swap]
    congr 1; apply List.map_congr_left; intro j _
    rw [← sumList_map_mul_left (P j)]
    congr 1; apply List.map_congr_left; intro d _; grind
  have hL : (fun d => dO d * sumList (ks.map (fun j => P j * (dS_var j - mean_ds) * V j d + P j * dV_var j d)))
      = (fun d => sumList (ks.map (fun j => P j * dS_var j * (dO d * V j d) + (P j * (dO d * V j d)) * (-mean_ds) + (P j * dO d) * dV_var j d))) := by
    funext d
    rw [← sumList_map_mul_left (dO d)]
    congr 1; apply List.map_congr_left; intro j _; grind
  rw [hL, sumList_swap]
  have hSplit : (fun j => sumList (ds.map (fun d => P j * dS_var j * (dO d * V j d) + (P j * (dO d * V j d)) * (-mean_ds) + (P j * dO d) * dV_var j d)))
      = (fun j => (P j * dS_var j * sumList (ds.map (fun d => dO d * V j d)) + (P j * sumList (ds.map (fun d => dO d * V j d))) * (-mean_ds)) + sumList (ds.map (fun d => (P j * dO d) * dV_var j d))) := by
    funext j
    simp only [sumList_map_add]
    rw [sumList_map_mul_left (P j * dS_var j), sumList_map_mul_right (-mean_ds), sumList_map_mul_left (P j)]
  rw [hSplit]
  simp only [sumList_map_add]
  rw [sumList_map_mul_right (-mean_ds)]
  have hR : (fun j => P j * (sumList (ds.map (fun d => dO d * V j d)) - Delta) * dS_var j)
      = (fun j => P j * dS_var j * sumList (ds.map (fun d => dO d * V j d)) + (-Delta) * (P j * dS_var j)) := by
    funext j; grind
  rw [hR, sumList_map_add, sumList_map_mul_left (-Delta), ← hDelta]
  grind

/-- 9b. Exact Softcap + QK-dot Chain Rule (`gqa_flex_attn_bwd_dq.bean`, `gqa_flex_attn_bwd_dk.bean`). -/
theorem attn_bwd_softcap_qk_vjp
    (ds : List β) (Q K dQ_var dK_var : β → R) (ds_biased scale cap inv_cap t : R)
    (h_inv : cap * inv_cap = 1) :
    let d_raw := scale * sumList (ds.map (fun d => dQ_var d * K d + Q d * dK_var d))
    let d_capped := cap * ((1 - t * t) * (d_raw * inv_cap))
    let ds_raw := ds_biased * (1 - t * t)
    ds_biased * d_capped
      = sumList (ds.map (fun d => ((ds_raw * scale) * K d) * dQ_var d + ((ds_raw * scale) * Q d) * dK_var d)) := by
  simp only
  rw [sumList_map_add, sumList_map_add]
  have h1 : (fun d => ds_biased * (1 - t * t) * scale * K d * dQ_var d)
      = (fun d => (ds_biased * (1 - t * t) * scale) * (dQ_var d * K d)) := by funext d; grind
  have h2 : (fun d => ds_biased * (1 - t * t) * scale * Q d * dK_var d)
      = (fun d => (ds_biased * (1 - t * t) * scale) * (Q d * dK_var d)) := by funext d; grind
  rw [h1, h2, sumList_map_mul_left, sumList_map_mul_left]
  have hcap : cap * ((1 - t * t) * (scale * (sumList (ds.map (fun d => dQ_var d * K d)) + sumList (ds.map (fun d => Q d * dK_var d))) * inv_cap))
      = (1 - t * t) * scale * (sumList (ds.map (fun d => dQ_var d * K d)) + sumList (ds.map (fun d => Q d * dK_var d))) := by
    have h0 : cap * inv_cap = 1 := h_inv
    grind
  rw [hcap]; grind

/-- 9c. Exact GQA Shared-KV Gradient Reduction (`gqa_grad_reduce.bean`). -/
theorem gqa_grad_reduce_exact (gs : List α) (dX_h : α → R) (dX_shared_var : R) :
    sumList (gs.map (fun g => dX_h g * dX_shared_var)) = sumList (gs.map dX_h) * dX_shared_var :=
  sumList_map_mul_right dX_shared_var dX_h gs

-- ============================================================================
-- 10. Optimisers & Newton-Schulz Orthogonalisation (`fused_adamw`, `newton_schulz_{gram,poly,apply}`)
-- ============================================================================

/-- 10a. Fused AdamW decoupled weight decay reduces identically to standard Adam when `wd = 0`,
    and applies exact multiplicative shrinkage `p * (1 - lr * wd) - step` in general. -/
theorem fused_adamw_decoupled_wd_exact (p g m lr b1 inv_bc1 inv_denom : R) :
    let m_new := b1 * m + (1 - b1) * g
    let p_adamw := fun wd => p * (1 - lr * wd) - lr * (m_new * inv_bc1) * inv_denom
    p_adamw 0 = p - lr * (m_new * inv_bc1) * inv_denom
    ∧ ∀ wd, p_adamw wd = p - lr * (wd * p + (m_new * inv_bc1) * inv_denom) := by
  refine ⟨by grind, fun wd => by grind⟩

/-- 10b. Batched Gram matrix `A = X @ X^T` is identically symmetric (`A_{i,j} = A_{j,i}`),
    justifying `A^2 = A @ A^T` in `specs/optim/newton_schulz_poly.bean`. -/
theorem newton_schulz_gram_symmetric (ks : List α) (X : β → α → R) (i j : β) :
    sumList (ks.map (fun k => X i k * X j k)) = sumList (ks.map (fun k => X j k * X i k)) := by
  congr 1; apply List.map_congr_left; intro k _; grind

/-- 10c. Newton-Schulz quintic update `Y = a*X + (b*A + c*(A @ A^T)) @ X` equals `a*X + b*(A@X) + c*(A@(A@X))`
    for any symmetric `A` (`newton_schulz_{gram,poly,apply}.bean`). -/
theorem newton_schulz_quintic_poly_exact
    (ms : List α) (A : α → α → R) (X : α → β → R) (a b c : R)
    (hSym : ∀ u v, A u v = A v u) (i : α) (k : β) :
    let B := fun r j => b * A r j + c * sumList (ms.map (fun t => A r t * A j t))
    a * X i k + sumList (ms.map (fun j => B i j * X j k))
      = a * X i k
        + b * sumList (ms.map (fun j => A i j * X j k))
        + c * sumList (ms.map (fun t => A i t * sumList (ms.map (fun j => A t j * X j k)))) := by
  simp only
  have h1 : (fun j => (b * A i j + c * sumList (ms.map (fun t => A i t * A j t))) * X j k)
      = (fun j => b * (A i j * X j k) + c * sumList (ms.map (fun t => (A i t * (A t j * X j k))))) := by
    funext j
    have hsym_j : (fun t => A i t * A j t) = (fun t => A i t * A t j) := by
      funext t; rw [hSym j t]
    have hmul : sumList (ms.map (fun t => A i t * A t j)) * X j k
        = sumList (ms.map (fun t => A i t * (A t j * X j k))) := by
      rw [← sumList_map_mul_right (X j k)]
      congr 1; apply List.map_congr_left; intro t _; grind
    rw [hsym_j]; grind
  rw [h1, sumList_map_add, sumList_map_mul_left b, sumList_map_mul_left c, sumList_swap]
  have h2 : (fun t => sumList (ms.map (fun j => A i t * (A t j * X j k))))
      = (fun t => A i t * sumList (ms.map (fun j => A t j * X j k))) := by
    funext t; rw [sumList_map_mul_left (A i t)]
  rw [h2]; grind

-- ============================================================================
-- 11. Alignment, RL & Distillation Losses (`flce`, `kl_jsd`, `grpo`, `dpo`, `fused_swiglu_linear`)
-- ============================================================================

/-- 11a. Exact FLCE backward `dH` linear-head chain rule (`specs/loss/flce_bwd_dh.bean`). -/
theorem flce_bwd_dh_exact_vjp
    (vs : List α) (ds : List β) (dZ : α → R) (W : α → β → R) (dH_var : β → R) :
    sumList (vs.map (fun v => dZ v * sumList (ds.map (fun d => dH_var d * W v d))))
      = sumList (ds.map (fun d => sumList (vs.map (fun v => dZ v * W v d)) * dH_var d)) := by
  have hL : (fun v => dZ v * sumList (ds.map (fun d => dH_var d * W v d)))
      = (fun v => sumList (ds.map (fun d => (dZ v * W v d) * dH_var d))) := by
    funext v; rw [← sumList_map_mul_left (dZ v)]
    congr 1; apply List.map_congr_left; intro d _; grind
  rw [hL, sumList_swap]
  congr 1; apply List.map_congr_left; intro d _
  rw [sumList_map_mul_right (dH_var d)]

/-- 11b. Exact analytical derivatives of ALL THREE modes in `specs/loss/kl_jsd_bwd.bean`:
    (1) Forward KL: `-p * dlq`,
    (2) Reverse KL: `q * (lq - lp + 1) * dlq`,
    (3) Generalized `JSD_beta`: exact cancellation of the `m^{-1}` terms yields `(1 - beta) * q * (lq - lm) * dlq`! -/
theorem kl_jsd_bwd_exact_vjp (p q lp lq lm beta m inv_m dlq : R)
    (hm_def : m = beta * p + (1 - beta) * q)
    (hm_inv : m * inv_m = 1) :
    let dq := q * dlq
    let d_lm := (1 - beta) * dq * inv_m
    let d_fkl := p * (-dlq)
    let d_rkl := dq * (lq - lp) + q * dlq
    let d_jsd := beta * p * (-d_lm) + (1 - beta) * (dq * (lq - lm) + q * (dlq - d_lm))
    d_fkl = (-p) * dlq
    ∧ d_rkl = (q * (lq - lp + 1)) * dlq
    ∧ d_jsd = ((1 - beta) * q * (lq - lm)) * dlq := by
  refine ⟨by grind, by grind, ?_⟩
  have hcancel : (beta * p + (1 - beta) * q) * inv_m = 1 := by rw [← hm_def]; exact hm_inv
  have hkey : -(beta * p * ((1 - beta) * (q * dlq) * inv_m))
              + (1 - beta) * (q * (dlq - (1 - beta) * (q * dlq) * inv_m)) = 0 := by
    have hfactor : -(beta * p * ((1 - beta) * (q * dlq) * inv_m))
                   + (1 - beta) * (q * (dlq - (1 - beta) * (q * dlq) * inv_m))
        = (1 - beta) * q * dlq * (1 - (beta * p + (1 - beta) * q) * inv_m) := by grind
    rw [hfactor, hcancel]; grind
  grind

/-- 11c. Exact GRPO / PPO / DAPO k3 KL derivative + unclipped surrogate derivative (`specs/loss/grpo_loss_bwd.bean`). -/
theorem grpo_k3_kl_grad_exact (ratio adv e_ref_m_lp beta dlp : R) :
    let d_surr_unclipped := -(ratio * dlp) * adv
    let d_kl_k3 := (-e_ref_m_lp * dlp) - (-dlp)
    d_surr_unclipped + beta * d_kl_k3 = (-(ratio * adv) + beta * (1 - e_ref_m_lp)) * dlp := by
  grind

/-- 11d. Exact DPO / SimPO / CPO label-smoothing gradient cancellation & antisymmetry (`specs/loss/dpo_loss_bwd.bean`):
    `-(1 - ls) * sig_neg + ls * (1 - sig_neg) = ls - sig_neg` and `d_pi_w + d_pi_l = 0`. -/
theorem dpo_loss_grad_cancellation_exact (ls sig_neg beta dloss : R) :
    let d_z := -(1 - ls) * sig_neg + ls * (1 - sig_neg)
    let d_pi_w := dloss * beta * (ls - sig_neg)
    let d_pi_l := -d_pi_w
    d_z = ls - sig_neg ∧ d_pi_w + d_pi_l = 0 := by
  constructor <;> grind

-- ============================================================================
-- 12. GRN-v3 Exact Mathematical Proofs (`specs/grn/*.bean`, Chokyotager/GatedRelayNet)
-- ============================================================================

/-- 12a. Exact Causal Conv1D + SiLU backward VJP (`grn_conv4_silu_bwd_dx.bean` & `grn_conv4_silu_bwd_dw.bean`):
    for every tap `k`, the SiLU chain rule `d(c * sig) = sig*(1 + c*(1 - sig))*dc` distributes cleanly into `dXP` and `dW`. -/
theorem grn_conv_silu_bwd_exact_vjp (ks : List α) (X W dX_var dW_var : α → R) (c sig dy : R) :
    let dc_var := sumList (ks.map (fun k => dX_var k * W k + X k * dW_var k))
    let dsig := sig * (1 - sig) * dc_var
    let dY_diff := dc_var * sig + c * dsig
    let dc := dy * sig * (1 + c * (1 - sig))
    dy * dY_diff = sumList (ks.map (fun k => (dc * W k) * dX_var k + (dc * X k) * dW_var k)) := by
  simp only
  rw [sumList_map_add, sumList_map_add]
  have h1 : (fun k => dy * sig * (1 + c * (1 - sig)) * W k * dX_var k)
      = (fun k => (dy * sig * (1 + c * (1 - sig))) * (dX_var k * W k)) := by funext k; grind
  have h2 : (fun k => dy * sig * (1 + c * (1 - sig)) * X k * dW_var k)
      = (fun k => (dy * sig * (1 + c * (1 - sig))) * (X k * dW_var k)) := by funext k; grind
  rw [h1, h2, sumList_map_mul_left, sumList_map_mul_left]; grind

/-- 12b. Exact Single-Pass O(1) GRN-v3 Recurrent Step Equivalence (`specs/grn/grn_recurrent_step_fwd.bean`):
    proves the fused single-pass readout `alpha * <S_v, R> + delta_v * <Kw, R>` equals the exact
    two-step `GatedRelayNet.step` matrix readout `<S_new_v, R>` where `S_new = alpha*S + delta ⊗ Kw`. -/
theorem grn_recurrent_step_single_pass_exact
    (ks : List α) (S_row Kw R_vec : α → R) (a b Vw_v : R) :
    let sk := sumList (ks.map (fun k => S_row k * Kw k))
    let sr := sumList (ks.map (fun k => S_row k * R_vec k))
    let kr := sumList (ks.map (fun k => Kw k * R_vec k))
    let delta := Vw_v - b * (a * sk)
    let S_new := fun k => a * S_row k + delta * Kw k
    sumList (ks.map (fun k => S_new k * R_vec k)) = a * sr + delta * kr := by
  simp only
  have h1 : (fun k => (a * S_row k + (Vw_v - b * (a * sumList (ks.map (fun k => S_row k * Kw k)))) * Kw k) * R_vec k)
      = (fun k => a * (S_row k * R_vec k) + (Vw_v - b * (a * sumList (ks.map (fun k => S_row k * Kw k)))) * (Kw k * R_vec k)) := by
    funext k; grind
  rw [h1, sumList_map_add, sumList_map_mul_left a, sumList_map_mul_left]

/-- 12c. Exact GRN-v3 WY Chunkwise ≡ Recurrent Step-by-Step Equivalence
    (`grn_gram_decay_fwd`, `grn_wy_w_fwd`, `grn_wy_s_update_fwd`, `grn_chunk_output_{inter_,}fwd` ≡ `grn_recurrent_step_fwd`):
    for arbitrary initial state `S0`, keys `k0, k1`, read vectors `r0, r1`, values `v0, v1`,
    decays `a0, a1`, and erase gates `b0, b1`, proves BOTH the final state `S_wy = S_rec` AND
    both step outputs `O0_wy = O0_rec`, `O1_wy = O1_rec` hold IDENTICALLY over any `CommRing R`! -/
theorem grn_wy_chunk_equiv_recurrent_2step
    (ks : List α) (S0_row k0 k1 r0 r1 : α → R) (v0 v1 a0 a1 b0 b1 : R) :
    -- Step-by-step exact recurrent execution (`GatedRelayNet.step` twice):
    let pred0 := a0 * sumList (ks.map (fun j => S0_row j * k0 j))
    let d0 := v0 - b0 * pred0
    let S1 := fun j => a0 * S0_row j + d0 * k0 j
    let O0_rec := sumList (ks.map (fun j => S1 j * r0 j))
    let pred1 := a1 * sumList (ks.map (fun j => S1 j * k1 j))
    let d1 := v1 - b1 * pred1
    let S2_rec := fun j => a1 * S1 j + d1 * k1 j
    let O1_rec := sumList (ks.map (fun j => S2_rec j * r1 j))
    -- Parallel WY chunkwise execution (`L_mat * [U, P] = [V, Yp]`, `W = U - P @ S0^T`, `S_wy`, `O_wy`):
    let k1k0 := sumList (ks.map (fun j => k1 j * k0 j))
    let L10 := b1 * a1 * k1k0
    let U0 := v0
    let U1 := v1 - L10 * U0
    let P0 := fun j => b0 * a0 * k0 j
    let P1 := fun j => b1 * (a0 * a1) * k1 j - L10 * P0 j
    let W0 := U0 - sumList (ks.map (fun j => P0 j * S0_row j))
    let W1 := U1 - sumList (ks.map (fun j => P1 j * S0_row j))
    let S2_wy := fun j => (a0 * a1) * S0_row j + a1 * W0 * k0 j + W1 * k1 j
    let O0_wy := a0 * sumList (ks.map (fun j => S0_row j * r0 j)) + sumList (ks.map (fun j => r0 j * k0 j)) * W0
    let O1_wy := (a0 * a1) * sumList (ks.map (fun j => S0_row j * r1 j))
                 + a1 * sumList (ks.map (fun j => r1 j * k0 j)) * W0
                 + sumList (ks.map (fun j => r1 j * k1 j)) * W1
    (∀ j, S2_wy j = S2_rec j) ∧ O0_wy = O0_rec ∧ O1_wy = O1_rec := by
  simp only
  have hS0k0 : sumList (ks.map (fun j => b0 * a0 * k0 j * S0_row j))
      = b0 * a0 * sumList (ks.map (fun j => S0_row j * k0 j)) := by
    have h : (fun j => b0 * a0 * k0 j * S0_row j) = (fun j => (b0 * a0) * (S0_row j * k0 j)) := by funext j; grind
    rw [h, sumList_map_mul_left]
  have hW0 : v0 - sumList (ks.map (fun j => b0 * a0 * k0 j * S0_row j))
      = v0 - b0 * (a0 * sumList (ks.map (fun j => S0_row j * k0 j))) := by
    rw [hS0k0]; grind
  have hS1k1 : sumList (ks.map (fun j => (a0 * S0_row j + (v0 - b0 * (a0 * sumList (ks.map (fun j => S0_row j * k0 j)))) * k0 j) * k1 j))
      = a0 * sumList (ks.map (fun j => S0_row j * k1 j))
        + (v0 - b0 * (a0 * sumList (ks.map (fun j => S0_row j * k0 j)))) * sumList (ks.map (fun j => k1 j * k0 j)) := by
    have h : (fun j => (a0 * S0_row j + (v0 - b0 * (a0 * sumList (ks.map (fun j => S0_row j * k0 j)))) * k0 j) * k1 j)
        = (fun j => a0 * (S0_row j * k1 j) + (v0 - b0 * (a0 * sumList (ks.map (fun j => S0_row j * k0 j)))) * (k1 j * k0 j)) := by
      funext j; grind
    rw [h, sumList_map_add, sumList_map_mul_left a0, sumList_map_mul_left]
  have hP1S0 : sumList (ks.map (fun j => (b1 * (a0 * a1) * k1 j - b1 * a1 * sumList (ks.map (fun j => k1 j * k0 j)) * (b0 * a0 * k0 j)) * S0_row j))
      = b1 * (a0 * a1) * sumList (ks.map (fun j => S0_row j * k1 j))
        - (b1 * a1 * sumList (ks.map (fun j => k1 j * k0 j)) * (b0 * a0)) * sumList (ks.map (fun j => S0_row j * k0 j)) := by
    have h : (fun j => (b1 * (a0 * a1) * k1 j - b1 * a1 * sumList (ks.map (fun j => k1 j * k0 j)) * (b0 * a0 * k0 j)) * S0_row j)
        = (fun j => (b1 * (a0 * a1)) * (S0_row j * k1 j) - (b1 * a1 * sumList (ks.map (fun j => k1 j * k0 j)) * (b0 * a0)) * (S0_row j * k0 j)) := by
      funext j; grind
    rw [h, sumList_map_sub, sumList_map_mul_left, sumList_map_mul_left]
  have hW1 : v1 - b1 * a1 * sumList (ks.map (fun j => k1 j * k0 j)) * v0
             - sumList (ks.map (fun j => (b1 * (a0 * a1) * k1 j - b1 * a1 * sumList (ks.map (fun j => k1 j * k0 j)) * (b0 * a0 * k0 j)) * S0_row j))
      = v1 - b1 * (a1 * sumList (ks.map (fun j => (a0 * S0_row j + (v0 - b0 * (a0 * sumList (ks.map (fun j => S0_row j * k0 j)))) * k0 j) * k1 j))) := by
    rw [hP1S0, hS1k1]; grind
  have hS2 : ∀ j,
      a0 * a1 * S0_row j
        + a1 * (v0 - sumList (ks.map (fun j => b0 * a0 * k0 j * S0_row j))) * k0 j
        + (v1 - b1 * a1 * sumList (ks.map (fun j => k1 j * k0 j)) * v0
           - sumList (ks.map (fun j => (b1 * (a0 * a1) * k1 j - b1 * a1 * sumList (ks.map (fun j => k1 j * k0 j)) * (b0 * a0 * k0 j)) * S0_row j))) * k1 j
      = a1 * (a0 * S0_row j + (v0 - b0 * (a0 * sumList (ks.map (fun j => S0_row j * k0 j)))) * k0 j)
        + (v1 - b1 * (a1 * sumList (ks.map (fun j => (a0 * S0_row j + (v0 - b0 * (a0 * sumList (ks.map (fun j => S0_row j * k0 j)))) * k0 j) * k1 j)))) * k1 j := by
    intro j; rw [hW0, hW1]; grind
  refine ⟨hS2, ?_, ?_⟩
  · rw [hW0]
    have hO0 : (fun j => (a0 * S0_row j + (v0 - b0 * (a0 * sumList (ks.map (fun j => S0_row j * k0 j)))) * k0 j) * r0 j)
        = (fun j => a0 * (S0_row j * r0 j) + (r0 j * k0 j) * (v0 - b0 * (a0 * sumList (ks.map (fun j => S0_row j * k0 j))))) := by
      funext j; grind
    rw [hO0, sumList_map_add, sumList_map_mul_left a0, sumList_map_mul_right]
  · have hO1_eq : sumList (ks.map (fun j => (a1 * (a0 * S0_row j + (v0 - b0 * (a0 * sumList (ks.map (fun j => S0_row j * k0 j)))) * k0 j)
        + (v1 - b1 * (a1 * sumList (ks.map (fun j => (a0 * S0_row j + (v0 - b0 * (a0 * sumList (ks.map (fun j => S0_row j * k0 j)))) * k0 j) * k1 j)))) * k1 j) * r1 j))
      = sumList (ks.map (fun j => (a0 * a1 * S0_row j
          + a1 * (v0 - sumList (ks.map (fun j => b0 * a0 * k0 j * S0_row j))) * k0 j
          + (v1 - b1 * a1 * sumList (ks.map (fun j => k1 j * k0 j)) * v0
             - sumList (ks.map (fun j => (b1 * (a0 * a1) * k1 j - b1 * a1 * sumList (ks.map (fun j => k1 j * k0 j)) * (b0 * a0 * k0 j)) * S0_row j))) * k1 j) * r1 j)) := by
      congr 1; apply List.map_congr_left; intro j _; rw [hS2 j]
    rw [hO1_eq]
    let W0v := v0 - sumList (ks.map (fun j => b0 * a0 * k0 j * S0_row j))
    let W1v := v1 - b1 * a1 * sumList (ks.map (fun j => k1 j * k0 j)) * v0
               - sumList (ks.map (fun j => (b1 * (a0 * a1) * k1 j - b1 * a1 * sumList (ks.map (fun j => k1 j * k0 j)) * (b0 * a0 * k0 j)) * S0_row j))
    have hO1_sp : (fun j => (a0 * a1 * S0_row j + a1 * W0v * k0 j + W1v * k1 j) * r1 j)
        = (fun j => ((a0 * a1) * (S0_row j * r1 j) + (a1 * W0v) * (r1 j * k0 j)) + W1v * (r1 j * k1 j)) := by
      funext j; grind
    rw [hO1_sp]
    simp only [sumList_map_add]
    rw [sumList_map_mul_left (a0 * a1), sumList_map_mul_left (a1 * W0v), sumList_map_mul_left W1v]
    grind

/-- 12d. Exact GRN-v3 Stage 3 Chunk Output Backward `dR` VJP (`grn_chunk_output_bwd_dr{_inter,}.bean`):
    proves `dR_inter + dR_intra` is the exact analytical VJP of `O_inter + O_intra` w.r.t. read vector `R`. -/
theorem grn_chunk_output_bwd_dr_exact_vjp
    (cs : List α) (es : List β)
    (dO dR_var : β → R) (S_hist : β → β → R) (Kw W_all : α → β → R) (dm : α → R) (eg_i : R) :
    let dO_inter := fun v => eg_i * sumList (es.map (fun k => dR_var k * S_hist v k))
    let dO_intra := fun v => sumList (cs.map (fun j => dm j * sumList (es.map (fun k => dR_var k * Kw j k)) * W_all j v))
    let dR_inter := fun k => eg_i * sumList (es.map (fun v => dO v * S_hist v k))
    let dR_intra := fun k => sumList (cs.map (fun j => dm j * sumList (es.map (fun v => dO v * W_all j v)) * Kw j k))
    sumList (es.map (fun v => dO v * (dO_inter v + dO_intra v)))
      = sumList (es.map (fun k => (dR_inter k + dR_intra k) * dR_var k)) := by
  simp only
  have hSplitL : (fun v => dO v * (eg_i * sumList (es.map (fun k => dR_var k * S_hist v k))
                   + sumList (cs.map (fun j => dm j * sumList (es.map (fun k => dR_var k * Kw j k)) * W_all j v))))
      = (fun v => (eg_i * dO v) * sumList (es.map (fun k => dR_var k * S_hist v k))
                   + dO v * sumList (cs.map (fun j => dm j * sumList (es.map (fun k => dR_var k * Kw j k)) * W_all j v))) := by
    funext v; grind
  have hSplitR : (fun k => (eg_i * sumList (es.map (fun v => dO v * S_hist v k))
                   + sumList (cs.map (fun j => dm j * sumList (es.map (fun v => dO v * W_all j v)) * Kw j k))) * dR_var k)
      = (fun k => (eg_i * dR_var k) * sumList (es.map (fun v => dO v * S_hist v k))
                   + sumList (cs.map (fun j => dm j * sumList (es.map (fun v => dO v * W_all j v)) * Kw j k)) * dR_var k) := by
    funext k; grind
  rw [hSplitL, hSplitR, sumList_map_add, sumList_map_add]
  have hInter : sumList (es.map (fun v => (eg_i * dO v) * sumList (es.map (fun k => dR_var k * S_hist v k))))
      = sumList (es.map (fun k => (eg_i * dR_var k) * sumList (es.map (fun v => dO v * S_hist v k)))) := by
    have h1 : (fun v => (eg_i * dO v) * sumList (es.map (fun k => dR_var k * S_hist v k)))
        = (fun v => sumList (es.map (fun k => (eg_i * dR_var k) * (dO v * S_hist v k)))) := by
      funext v; rw [← sumList_map_mul_left (eg_i * dO v)]
      congr 1; apply List.map_congr_left; intro k _; grind
    rw [h1, sumList_swap]
    congr 1; apply List.map_congr_left; intro k _
    rw [sumList_map_mul_left (eg_i * dR_var k)]
  have hIntra : sumList (es.map (fun v => dO v * sumList (cs.map (fun j => dm j * sumList (es.map (fun k => dR_var k * Kw j k)) * W_all j v))))
      = sumList (es.map (fun k => sumList (cs.map (fun j => dm j * sumList (es.map (fun v => dO v * W_all j v)) * Kw j k)) * dR_var k)) := by
    have hL1 : (fun v => dO v * sumList (cs.map (fun j => dm j * sumList (es.map (fun k => dR_var k * Kw j k)) * W_all j v)))
        = (fun v => sumList (cs.map (fun j => (dm j * sumList (es.map (fun k => dR_var k * Kw j k))) * (dO v * W_all j v)))) := by
      funext v; rw [← sumList_map_mul_left (dO v)]
      congr 1; apply List.map_congr_left; intro j _; grind
    have hR1 : (fun k => sumList (cs.map (fun j => dm j * sumList (es.map (fun v => dO v * W_all j v)) * Kw j k)) * dR_var k)
        = (fun k => sumList (cs.map (fun j => (dm j * sumList (es.map (fun v => dO v * W_all j v))) * (dR_var k * Kw j k)))) := by
      funext k; rw [← sumList_map_mul_right (dR_var k)]
      congr 1; apply List.map_congr_left; intro j _; grind
    have hSwL := sumList_swap es cs (fun v j => dm j * sumList (es.map (fun k => dR_var k * Kw j k)) * (dO v * W_all j v))
    have hSwR := sumList_swap es cs (fun k j => dm j * sumList (es.map (fun v => dO v * W_all j v)) * (dR_var k * Kw j k))
    rw [hL1, hR1, hSwL, hSwR]
    congr 1; apply List.map_congr_left; intro j _
    rw [sumList_map_mul_left, sumList_map_mul_left]; grind
  rw [hInter, hIntra]

/-- 12e. Exact GRN-v3 Headwise RMSNorm + SiLU Output Gate Backward VJP (`grn_head_rmsnorm_silu_gate_bwd.bean`). -/
theorem grn_head_rmsnorm_silu_gate_bwd_exact_vjp
    (idxs : List α) (O W G sig dY dO_var dG_var : α → R) (inv_rms invE : R) :
    let silu := fun j => G j * sig j
    let dsilu := fun j => sig j * (1 + G j * (1 - sig j))
    let d_inv_rms := -(inv_rms * inv_rms * inv_rms * invE * sumList (idxs.map (fun i => O i * dO_var i)))
    let dot_dw := sumList (idxs.map (fun i => (dY i * silu i) * W i * O i))
    let coeff := dot_dw * inv_rms * inv_rms * inv_rms * invE
    sumList (idxs.map (fun j =>
      dY j * ((dO_var j * inv_rms * W j + O j * d_inv_rms * W j) * silu j
              + (O j * inv_rms * W j) * (dsilu j * dG_var j))))
    = sumList (idxs.map (fun j =>
      ((dY j * silu j) * W j * inv_rms - O j * coeff) * dO_var j
      + (dY j * (O j * inv_rms * W j) * dsilu j) * dG_var j)) := by
  have hBase := rmsnorm_bwd_exact_vjp idxs O W (fun j => dY j * (G j * sig j)) dO_var (fun _ => 0) inv_rms invE
  simp only at hBase ⊢
  have hL : (fun j => dY j * ((dO_var j * inv_rms * W j
                + O j * -(inv_rms * inv_rms * inv_rms * invE * sumList (idxs.map (fun i => O i * dO_var i))) * W j) * (G j * sig j)
              + O j * inv_rms * W j * (sig j * (1 + G j * (1 - sig j)) * dG_var j)))
      = (fun j => (dY j * (G j * sig j)) * (dO_var j * inv_rms * W j
                + O j * -(inv_rms * inv_rms * inv_rms * invE * sumList (idxs.map (fun i => O i * dO_var i))) * W j
                + O j * inv_rms * 0)
              + dY j * (O j * inv_rms * W j) * (sig j * (1 + G j * (1 - sig j))) * dG_var j) := by
    funext j; grind
  have hR : (fun j => (dY j * (G j * sig j) * W j * inv_rms
                - O j * (sumList (idxs.map (fun i => dY i * (G i * sig i) * W i * O i)) * inv_rms * inv_rms * inv_rms * invE)) * dO_var j
              + dY j * (O j * inv_rms * W j) * (sig j * (1 + G j * (1 - sig j))) * dG_var j)
      = (fun j => ((dY j * (G j * sig j) * W j * inv_rms
                - O j * (sumList (idxs.map (fun i => dY i * (G i * sig i) * W i * O i)) * inv_rms * inv_rms * inv_rms * invE)) * dO_var j
              + dY j * (G j * sig j) * (O j * inv_rms) * 0)
              + dY j * (O j * inv_rms * W j) * (sig j * (1 + G j * (1 - sig j))) * dG_var j) := by
    funext j; grind
  rw [hL, hR, sumList_map_add, hBase, ← sumList_map_add]

end Proofs

-- Axiom audit: verify ZERO `sorryAx` and ZERO custom axioms across ALL 31 theorems!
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
#print axioms attn_bwd_exact_vjp
#print axioms attn_bwd_softcap_qk_vjp
#print axioms gqa_grad_reduce_exact
#print axioms fused_adamw_decoupled_wd_exact
#print axioms newton_schulz_gram_symmetric
#print axioms newton_schulz_quintic_poly_exact
#print axioms flce_bwd_dh_exact_vjp
#print axioms kl_jsd_bwd_exact_vjp
#print axioms grpo_k3_kl_grad_exact
#print axioms dpo_loss_grad_cancellation_exact
#print axioms grn_conv_silu_bwd_exact_vjp
#print axioms grn_recurrent_step_single_pass_exact
#print axioms grn_wy_chunk_equiv_recurrent_2step
#print axioms grn_chunk_output_bwd_dr_exact_vjp
#print axioms grn_head_rmsnorm_silu_gate_bwd_exact_vjp

end CuBeanMathSpecs
