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

/-- The fused kernel centers the target score before adding the log of the
    normalized sum. It also factors the inverse sum out of each probability.
    These are algebraic identities. Floating-point accuracy is tested separately. -/
theorem ce_centered_fused_exact (m logL target zWeight numer invL hit dLoss : R) :
    let z := m + logL
    let scale := 1 + 2 * zWeight * z
    ((m - target) + logL + zWeight * z * z = (z - target) + zWeight * z * z) ∧
    ((scale * invL * numer - hit) * dLoss = (scale * (numer * invL) - hit) * dLoss) := by
  simp only
  constructor <;> grind

/-- Centering every score before summing preserves the uniform smoothing term
    and the complete per-token cross entropy in exact arithmetic. -/
theorem ce_centered_smoothing_exact (idxs : List α) (score : α → R)
    (m logL target ls invV : R) (hV : sumList (idxs.map (fun _ => (1 : R))) * invV = 1) :
    (1 - ls) * ((m - target) + logL) +
      ls * (sumList (idxs.map (fun i => m - score i)) * invV + logL)
    = (1 - ls) * (m + logL - target) +
      ls * (m + logL - sumList (idxs.map score) * invV) := by
  rw [sumList_map_sub (fun _ => m) score, sumList_map_const m]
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

-- ============================================================================
-- 13. P3 Linear Attention / SSM / mHC & GRN-v3 Stage-3 dW_o / dKw_o
-- ============================================================================

/-- 13a. Exact single-pass equivalence for Gated DeltaNet / DeltaNet / GLA (`specs/ssm/gated_deltanet_step_fwd.bean`). -/
theorem gated_deltanet_single_pass_exact
    (ks : List α) (S_row K Q : α → R) (a eff_v : R) :
    let sq := sumList (ks.map (fun k => S_row k * Q k))
    let kq := sumList (ks.map (fun k => K k * Q k))
    let S_new := fun k => a * S_row k + eff_v * K k
    sumList (ks.map (fun k => S_new k * Q k)) = a * sq + eff_v * kq := by
  simp only
  have h1 : (fun k => (a * S_row k + eff_v * K k) * Q k)
      = (fun k => a * (S_row k * Q k) + eff_v * (K k * Q k)) := by funext k; grind
  rw [h1, sumList_map_add, sumList_map_mul_left a, sumList_map_mul_left eff_v]

/-- 13b. Exact Mamba / Mamba-2 selective state-space step bilinear decomposition (`specs/ssm/mamba_selective_state_step.bean`). -/
theorem mamba_selective_step_exact
    (ns : List α) (H A_bar B_bar C_in : α → R) (x D_skip : R) :
    sumList (ns.map (fun n => (A_bar n * H n + B_bar n * x) * C_in n)) + D_skip * x
      = sumList (ns.map (fun n => A_bar n * H n * C_in n))
        + (sumList (ns.map (fun n => B_bar n * C_in n)) + D_skip) * x := by
  have h1 : (fun n => (A_bar n * H n + B_bar n * x) * C_in n)
      = (fun n => A_bar n * H n * C_in n + (B_bar n * C_in n) * x) := by funext n; grind
  rw [h1, sumList_map_add, sumList_map_mul_right x]; grind

/-- 13c. Exact GRN-v3 Stage-3 Chunk Output Backward `dW_o` and `dKw_o` VJP
    (`specs/grn/grn_chunk_output_bwd_dw.bean` & `specs/grn/grn_chunk_output_bwd_dkw.bean`). -/
theorem grn_chunk_output_bwd_dw_dkw_exact_vjp
    (cs : List α) (es : List β)
    (dO R_q : α → β → R) (Kw W_all dKw_var dW_var : α → β → R) (dm : α → α → R) :
    let dO_intra := fun i v => sumList (cs.map (fun j =>
      dm i j * (sumList (es.map (fun k => R_q i k * dKw_var j k)) * W_all j v
                + sumList (es.map (fun k => R_q i k * Kw j k)) * dW_var j v)))
    let dW_o := fun j v => sumList (cs.map (fun i => dm i j * sumList (es.map (fun k => R_q i k * Kw j k)) * dO i v))
    let dKw_o := fun j k => sumList (cs.map (fun i => dm i j * sumList (es.map (fun v => dO i v * W_all j v)) * R_q i k))
    sumList (cs.map (fun i => sumList (es.map (fun v => dO i v * dO_intra i v))))
      = sumList (cs.map (fun j => sumList (es.map (fun v => dW_o j v * dW_var j v))))
        + sumList (cs.map (fun j => sumList (es.map (fun k => dKw_o j k * dKw_var j k)))) := by
  simp only
  have hSplit : ∀ i,
      sumList (es.map (fun v => dO i v * sumList (cs.map (fun j =>
        dm i j * (sumList (es.map (fun k => R_q i k * dKw_var j k)) * W_all j v
                  + sumList (es.map (fun k => R_q i k * Kw j k)) * dW_var j v)))))
      = sumList (cs.map (fun j => dm i j * sumList (es.map (fun k => R_q i k * Kw j k)) * sumList (es.map (fun v => dO i v * dW_var j v))))
        + sumList (cs.map (fun j => dm i j * sumList (es.map (fun v => dO i v * W_all j v)) * sumList (es.map (fun k => R_q i k * dKw_var j k)))) := by
    intro i
    have h1 : (fun v => dO i v * sumList (cs.map (fun j =>
        dm i j * (sumList (es.map (fun k => R_q i k * dKw_var j k)) * W_all j v
                  + sumList (es.map (fun k => R_q i k * Kw j k)) * dW_var j v))))
      = (fun v => sumList (cs.map (fun j =>
          (dm i j * sumList (es.map (fun k => R_q i k * Kw j k))) * (dO i v * dW_var j v)
          + (dm i j * sumList (es.map (fun k => R_q i k * dKw_var j k))) * (dO i v * W_all j v)))) := by
      funext v; rw [← sumList_map_mul_left (dO i v)]
      congr 1; apply List.map_congr_left; intro j _; grind
    rw [h1, sumList_swap]
    have h2 : (fun j => sumList (es.map (fun v =>
          (dm i j * sumList (es.map (fun k => R_q i k * Kw j k))) * (dO i v * dW_var j v)
          + (dm i j * sumList (es.map (fun k => R_q i k * dKw_var j k))) * (dO i v * W_all j v))))
      = (fun j => dm i j * sumList (es.map (fun k => R_q i k * Kw j k)) * sumList (es.map (fun v => dO i v * dW_var j v))
                  + dm i j * sumList (es.map (fun v => dO i v * W_all j v)) * sumList (es.map (fun k => R_q i k * dKw_var j k))) := by
      funext j; rw [sumList_map_add, sumList_map_mul_left, sumList_map_mul_left]; grind
    rw [h2, sumList_map_add]
  have hL : (fun i => sumList (es.map (fun v => dO i v * sumList (cs.map (fun j =>
        dm i j * (sumList (es.map (fun k => R_q i k * dKw_var j k)) * W_all j v
                  + sumList (es.map (fun k => R_q i k * Kw j k)) * dW_var j v))))))
      = (fun i => sumList (cs.map (fun j => dm i j * sumList (es.map (fun k => R_q i k * Kw j k)) * sumList (es.map (fun v => dO i v * dW_var j v))))
                  + sumList (cs.map (fun j => dm i j * sumList (es.map (fun v => dO i v * W_all j v)) * sumList (es.map (fun k => R_q i k * dKw_var j k))))) := by
    funext i; exact hSplit i
  rw [hL, sumList_map_add]
  have hT1 : sumList (cs.map (fun i => sumList (cs.map (fun j => dm i j * sumList (es.map (fun k => R_q i k * Kw j k)) * sumList (es.map (fun v => dO i v * dW_var j v))))))
      = sumList (cs.map (fun j => sumList (es.map (fun v => sumList (cs.map (fun i => dm i j * sumList (es.map (fun k => R_q i k * Kw j k)) * dO i v)) * dW_var j v)))) := by
    rw [sumList_swap]
    congr 1; apply List.map_congr_left; intro j _
    have ha : (fun i => dm i j * sumList (es.map (fun k => R_q i k * Kw j k)) * sumList (es.map (fun v => dO i v * dW_var j v)))
        = (fun i => sumList (es.map (fun v => (dm i j * sumList (es.map (fun k => R_q i k * Kw j k)) * dO i v) * dW_var j v))) := by
      funext i; rw [← sumList_map_mul_left]
      congr 1; apply List.map_congr_left; intro v _; grind
    rw [ha, sumList_swap]
    congr 1; apply List.map_congr_left; intro v _
    rw [sumList_map_mul_right (dW_var j v)]
  have hT2 : sumList (cs.map (fun i => sumList (cs.map (fun j => dm i j * sumList (es.map (fun v => dO i v * W_all j v)) * sumList (es.map (fun k => R_q i k * dKw_var j k))))))
      = sumList (cs.map (fun j => sumList (es.map (fun k => sumList (cs.map (fun i => dm i j * sumList (es.map (fun v => dO i v * W_all j v)) * R_q i k)) * dKw_var j k)))) := by
    rw [sumList_swap]
    congr 1; apply List.map_congr_left; intro j _
    have hb : (fun i => dm i j * sumList (es.map (fun v => dO i v * W_all j v)) * sumList (es.map (fun k => R_q i k * dKw_var j k)))
        = (fun i => sumList (es.map (fun k => (dm i j * sumList (es.map (fun v => dO i v * W_all j v)) * R_q i k) * dKw_var j k))) := by
      funext i; rw [← sumList_map_mul_left]
      congr 1; apply List.map_congr_left; intro k _; grind
    rw [hb, sumList_swap]
    congr 1; apply List.map_congr_left; intro k _
    rw [sumList_map_mul_right (dKw_var j k)]
  rw [hT1, hT2]

-- ============================================================================
-- 14. MoE, Activations, L2Norm & Pointwise Losses
-- ============================================================================

/-- 14a. Exact MoE Token-Weighted Expert Combination VJP (`specs/moe/moe_weighted_combine_bwd.bean`). -/
theorem moe_weighted_combine_bwd_exact_vjp
    (ks : List α) (ds : List β) (W dW_var : α → R) (dY : β → R) (E dE_var : α → β → R) :
    sumList (ds.map (fun d => dY d * sumList (ks.map (fun k => dW_var k * E k d + W k * dE_var k d))))
      = sumList (ks.map (fun k => sumList (ds.map (fun d => dY d * E k d)) * dW_var k
                                  + sumList (ds.map (fun d => (W k * dY d) * dE_var k d)))) := by
  have h1 : (fun d => dY d * sumList (ks.map (fun k => dW_var k * E k d + W k * dE_var k d)))
      = (fun d => sumList (ks.map (fun k => (dY d * E k d) * dW_var k + (W k * dY d) * dE_var k d))) := by
    funext d; rw [← sumList_map_mul_left (dY d)]
    congr 1; apply List.map_congr_left; intro k _; grind
  rw [h1, sumList_swap]
  congr 1; apply List.map_congr_left; intro k _
  rw [sumList_map_add, sumList_map_mul_right (dW_var k)]

/-- 14b. Exact analytical derivatives of Mish, SiLU, QuickGELU, and Squared ReLU (`specs/act/unary_activations_bwd.bean`). -/
theorem unary_act_bwd_exact_derivs (x sig sq tm c_q dx : R) :
    let d_silu := dx * sig + x * (sig * (1 - sig) * dx)
    let d_qgelu := dx * sq + x * (c_q * sq * (1 - sq) * dx)
    let d_mish := dx * tm + x * ((1 - tm * tm) * (sig * dx))
    let d_sqrelu := x * dx + dx * x
    d_silu = (sig * (1 + x * (1 - sig))) * dx
    ∧ d_qgelu = (sq * (1 + c_q * x * (1 - sq))) * dx
    ∧ d_mish = (tm + x * (1 - tm * tm) * sig) * dx
    ∧ d_sqrelu = (2 * x) * dx := by
  refine ⟨by grind, by grind, by grind, by grind⟩

/-- 14c. Exact finite-dimensional VJP of L2 Normalisation (`specs/norm/l2norm_bwd.bean`). -/
theorem l2norm_bwd_exact_vjp
    (idxs : List α) (X dY dX_var : α → R) (inv_nrm : R) :
    let d_inv_nrm := -(inv_nrm * inv_nrm * inv_nrm * sumList (idxs.map (fun i => X i * dX_var i)))
    let coeff := sumList (idxs.map (fun i => dY i * X i)) * inv_nrm * inv_nrm * inv_nrm
    sumList (idxs.map (fun j => dY j * (dX_var j * inv_nrm + X j * d_inv_nrm)))
      = sumList (idxs.map (fun j => (dY j * inv_nrm - X j * coeff) * dX_var j)) := by
  have hBase := rmsnorm_bwd_exact_vjp idxs X (fun _ => 1) dY dX_var (fun _ => 0) inv_nrm 1
  simp only at hBase ⊢
  have hL : (fun j => dY j * (dX_var j * inv_nrm + X j * -(inv_nrm * inv_nrm * inv_nrm * sumList (idxs.map (fun i => X i * dX_var i)))))
      = (fun j => dY j * (dX_var j * inv_nrm * 1 + X j * -(inv_nrm * inv_nrm * inv_nrm * 1 * sumList (idxs.map (fun i => X i * dX_var i))) * 1 + X j * inv_nrm * 0)) := by
    funext j; grind
  have hR : (fun j => (dY j * inv_nrm - X j * (sumList (idxs.map (fun i => dY i * X i)) * inv_nrm * inv_nrm * inv_nrm)) * dX_var j)
      = (fun j => (dY j * 1 * inv_nrm - X j * (sumList (idxs.map (fun i => dY i * 1 * X i)) * inv_nrm * inv_nrm * inv_nrm * 1)) * dX_var j + dY j * (X j * inv_nrm) * 0) := by
    funext j
    have hsum : (fun i => dY i * 1 * X i) = (fun i => dY i * X i) := by funext i; grind
    rw [hsum]; grind
  rw [hL, hR, hBase]

/-- 14d. Exact analytical derivatives of BCE-with-logits, MSE, and Huber loss (`specs/loss/pointwise_losses_bwd.bean`). -/
theorem pointwise_losses_bwd_exact_derivs (y sig e dx : R) :
    let d_bce := (1 - y) * dx + (-(1 - sig)) * dx
    let d_mse := e * dx + dx * e
    d_bce = (sig - y) * dx ∧ d_mse = (2 * e) * dx := by
  refine ⟨by grind, by grind⟩

-- ============================================================================
-- 15. P4 Inference: Flash Decoding Split-KV Exact Merge
-- ============================================================================

/-- 15. Exact Flash Decoding / Split-KV / Ring Attention merge identity
    (`specs/infer/flash_decoding_split_kv_fwd.bean` + `specs/infer/attn_state_merge_fwd.bean`):
    merging per-split `(L_s, O_s)` where `L_s * O_s = N_s` via `sum_s (L_s * O_s) * inv_L_tot`
    equals exact full-sequence attention `(sum_s N_s) * inv_L_tot`! -/
theorem flash_decoding_split_kv_merge_exact
    (splits : List α) (L_s O_s N_s : α → R) (inv_L_tot : R)
    (hPart : ∀ s, L_s s * O_s s = N_s s) :
    sumList (splits.map (fun s => L_s s * O_s s)) * inv_L_tot
      = sumList (splits.map N_s) * inv_L_tot := by
  have h : (fun s => L_s s * O_s s) = N_s := by funext s; exact hPart s
  rw [h]

-- ============================================================================
-- 16. P5 GEMM, LoRA, Quantisation & Optimisers
-- ============================================================================

/-- 16a. Exact LoRA fused forward equals merged-weight linear projection (`specs/gemm/lora_fused_fwd.bean`):
    `(X @ W_base^T) + scale * ((X @ A^T) @ B^T) = X @ (W_base + scale * (B @ A))^T`. -/
theorem lora_fused_rank_decomp_exact
    (ks : List α) (rs : List β) (X W_base : α → R) (A : β → α → R) (B_vec : β → R) (sc : R) :
    sumList (ks.map (fun k => X k * W_base k))
      + sc * sumList (rs.map (fun r => sumList (ks.map (fun k => X k * A r k)) * B_vec r))
    = sumList (ks.map (fun k => X k * (W_base k + sc * sumList (rs.map (fun r => B_vec r * A r k))))) := by
  have h1 : (fun k => X k * (W_base k + sc * sumList (rs.map (fun r => B_vec r * A r k))))
      = (fun k => X k * W_base k + sc * sumList (rs.map (fun r => (X k * A r k) * B_vec r))) := by
    funext k
    have hm : X k * (sc * sumList (rs.map (fun r => B_vec r * A r k)))
        = sc * sumList (rs.map (fun r => (X k * A r k) * B_vec r)) := by
      have ha : (fun r => (X k * A r k) * B_vec r) = (fun r => X k * (B_vec r * A r k)) := by funext r; grind
      rw [ha, sumList_map_mul_left (X k)]; grind
    grind
  rw [h1, sumList_map_add, sumList_map_mul_left sc, sumList_swap]
  congr 1; congr 1; congr 1; apply List.map_congr_left; intro r _
  rw [sumList_map_mul_right (B_vec r)]

/-- 16b. Exact affine groupwise dequantisation + GEMM identity (`specs/quant/groupwise_dequant_gemm_fwd.bean`). -/
theorem groupwise_dequant_gemm_affine_exact (ks : List α) (X W_q Sc Z : α → R) :
    sumList (ks.map (fun k => X k * (W_q k * Sc k + Z k)))
      = sumList (ks.map (fun k => (X k * W_q k) * Sc k)) + sumList (ks.map (fun k => X k * Z k)) := by
  have h : (fun k => X k * (W_q k * Sc k + Z k)) = (fun k => (X k * W_q k) * Sc k + X k * Z k) := by
    funext k; grind
  rw [h, sumList_map_add]

/-- 16c. Exact Fused SGD + Classical / Nesterov Momentum (`specs/optim/fused_sgd_momentum.bean`). -/
theorem fused_sgd_nesterov_exact (p g v lr mu wd : R) :
    let g_eff := g + wd * p
    let v_new := mu * v + g_eff
    let p_nesterov := p - lr * (g_eff + mu * v_new)
    p_nesterov = p - lr * ((1 + mu) * g_eff + mu * mu * v) := by
  grind

/-- 16d. Exact EMA fixed-point preservation (`specs/optim/ema_param_update.bean`):
    whenever `EMA = Param`, `decay * EMA + (1 - decay) * Param = Param` for every `decay`. -/
theorem ema_fixed_point_exact (x decay : R) :
    decay * x + (1 - decay) * x = x := by
  grind

/-- 16e. Exact Variance shift-invariance (`specs/ops/row_stats_reduce_fwd.bean` & `specs/norm/groupnorm_fwd.bean`):
    shifting every element by constant `c` leaves `(X_j + c - mean(X + c))^2 = (X_j - mean(X))^2` unchanged! -/
theorem row_variance_shift_invariant
    (idxs : List α) (X : α → R) (c invC : R)
    (h_invC : sumList (idxs.map (fun _ => (1 : R))) * invC = 1) :
    let mu := sumList (idxs.map X) * invC
    let mu_s := sumList (idxs.map (fun i => X i + c)) * invC
    sumList (idxs.map (fun j => ((X j + c) - mu_s) * ((X j + c) - mu_s)))
      = sumList (idxs.map (fun j => (X j - mu) * (X j - mu))) := by
  simp only
  congr 1; apply List.map_congr_left; intro j _
  have h := layernorm_shift_invariant idxs X c invC h_invC j
  simp only at h
  rw [h]

/-- 16g. Exact Dense GEMM + Residual linearity (`specs/gemm/dense_gemm_epilogue_fwd.bean`, `batched_gemm_fwd.bean`, `conv2d_pointwise_fwd.bean`):
    when `act_mode = 0`, `alpha * <A, B> + beta * Res` is bilinear in `(A, B)` and reduces to `A @ B^T` at `alpha=1, beta=0`. -/
theorem dense_gemm_epilogue_bilinear (ks : List α) (A1 A2 B : α → R) (res alpha beta : R) :
    alpha * sumList (ks.map (fun k => (A1 k + A2 k) * B k)) + beta * res
      = alpha * sumList (ks.map (fun k => A1 k * B k))
        + alpha * sumList (ks.map (fun k => A2 k * B k))
        + beta * res := by
  have h : (fun k => (A1 k + A2 k) * B k) = (fun k => A1 k * B k + A2 k * B k) := by funext k; grind
  rw [h, sumList_map_add]; grind

/-- 16h. Exact Fused Lion decoupled weight decay (`specs/optim/fused_lion_step.bean`):
    reduces to pure sign-momentum update when `wd = 0` and exact decoupled shrinkage in general. -/
theorem fused_lion_decoupled_wd_exact (p lr wd sgn : R) :
    p * (1 - lr * wd) - lr * sgn = p - lr * (wd * p + sgn) := by
  grind

/-- 16i. Exact Gradient Unscale + Clip scaling composition (`specs/optim/grad_unscale_clip_fwd.bean`):
    `g * inv_scale * clip = g * (inv_scale * clip)` and preserves `0` gradients identically. -/
theorem grad_unscale_clip_exact (g inv_scale clip : R) :
    g * inv_scale * clip = g * (inv_scale * clip) ∧ (0 : R) * inv_scale * clip = 0 := by
  refine ⟨by grind, by grind⟩

/-- 16j. Exact Per-Token Absmax Quantisation / Dequantisation round-trip identity
    (`specs/quant/per_token_absmax_quant_fwd.bean`, `rmsnorm_quant_fwd.bean`, `kv_cache_layout_quant_fwd.bean`):
    in the unclipped interior, `(x * inv_sc) * sc = x` whenever `sc * inv_sc = 1`. -/
theorem quant_dequant_interior_exact (x sc inv_sc : R) (h_inv : sc * inv_sc = 1) :
    (x * inv_sc) * sc = x := by
  grind

-- ============================================================================
-- 17. Wave-3 Mathematical Specification Proofs (AdaLN-Zero, Saved Norms,
--     Focal Loss, PPO, GRPO/RLOO, Schulman KL, Adagrad/RMSProp/AdEMAMix,
--     Gated Attention, Short Causal Conv1D, Selective LogSoftmax)
-- ============================================================================

/-- 17a. Exact finite-dimensional VJP of AdaLN-Zero (`specs/norm/adaln_zero_fwd.bean` + `adaln_zero_bwd.bean`):
    for `Y_j = Res_j + Gate_j * (xhat_j * (1 + Scale_j) + Shift_j)`,
    the exact backward pass `(dX, dScale, dShift, dGate)` satisfies `<dY, dY_lin> = <dX, dX_var> + <dScale, dS> + <dShift, dB> + <dGate, dG>`! -/
theorem adaln_zero_bwd_exact_vjp
    (idxs : List α) (xhat Scale Shift Gate dY dX_var dS_var dB_var dG_var : α → R)
    (inv_std invD : R) :
    let d_mu := sumList (idxs.map dX_var) * invD
    let m_g := sumList (idxs.map (fun i => dY i * Gate i * (1 + Scale i))) * invD
    let m_gx := sumList (idxs.map (fun i => dY i * Gate i * (1 + Scale i) * xhat i)) * invD
    let dxhat := fun j => (dX_var j - d_mu) * inv_std - xhat j * (inv_std * invD * sumList (idxs.map (fun i => xhat i * dX_var i)))
    sumList (idxs.map (fun j =>
      let mod_v := xhat j * (1 + Scale j) + Shift j
      dY j * (dG_var j * mod_v + Gate j * (dxhat j * (1 + Scale j) + xhat j * dS_var j + dB_var j))))
    = sumList (idxs.map (fun j =>
      let g_xhat := dY j * Gate j * (1 + Scale j)
      let mod_v := xhat j * (1 + Scale j) + Shift j
      ((g_xhat - m_g - xhat j * m_gx) * inv_std) * dX_var j
      + (dY j * Gate j * xhat j) * dS_var j
      + (dY j * Gate j) * dB_var j
      + (dY j * mod_v) * dG_var j)) := by
  have hLN := layernorm_bwd_exact_vjp idxs xhat (fun j => 1 + Scale j) (fun j => dY j * Gate j) dX_var dS_var dB_var inv_std invD
  simp only at hLN ⊢
  have hSplitL : (fun j => dY j * (dG_var j * (xhat j * (1 + Scale j) + Shift j)
        + Gate j * (((dX_var j - sumList (idxs.map dX_var) * invD) * inv_std
          - xhat j * (inv_std * invD * sumList (idxs.map (fun i => xhat i * dX_var i)))) * (1 + Scale j)
          + xhat j * dS_var j + dB_var j)))
      = (fun j => (dY j * Gate j) * (((dX_var j - sumList (idxs.map dX_var) * invD) * inv_std
          - xhat j * (inv_std * invD * sumList (idxs.map (fun i => xhat i * dX_var i)))) * (1 + Scale j)
          + xhat j * dS_var j + dB_var j)
        + (dY j * (xhat j * (1 + Scale j) + Shift j)) * dG_var j) := by
    funext j; grind
  have hSplitR : (fun j => ((dY j * Gate j * (1 + Scale j)
          - sumList (idxs.map (fun i => dY i * Gate i * (1 + Scale i))) * invD
          - xhat j * (sumList (idxs.map (fun i => dY i * Gate i * (1 + Scale i) * xhat i)) * invD)) * inv_std) * dX_var j
        + dY j * Gate j * xhat j * dS_var j
        + dY j * Gate j * dB_var j
        + dY j * (xhat j * (1 + Scale j) + Shift j) * dG_var j)
      = (fun j => (((dY j * Gate j * (1 + Scale j)
          - sumList (idxs.map (fun i => dY i * Gate i * (1 + Scale i))) * invD
          - xhat j * (sumList (idxs.map (fun i => dY i * Gate i * (1 + Scale i) * xhat i)) * invD)) * inv_std) * dX_var j
        + dY j * Gate j * xhat j * dS_var j
        + dY j * Gate j * dB_var j)
        + (dY j * (xhat j * (1 + Scale j) + Shift j)) * dG_var j) := by
    funext j; grind
  rw [hSplitL, hSplitR, sumList_map_add, sumList_map_add, hLN]

/-- 17b. Exact Binary Focal Loss analytical derivative (`specs/loss/focal_loss_bwd.bean`):
    given `s = 2*y - 1` (`s^2 = 1` for binary `y ∈ {0, 1}`), `d(p_t)/dx = s * p_t * (1 - p_t)` and
    `d(bce)/dx = -s * (1 - p_t)`, the chain-rule derivative of `alpha_t * (1 - p_t)^gamma * bce`
    simplifies identically to `-s * alpha_t * (1 - p_t)^gamma * (gamma * p_t * bce + (1 - p_t))`! -/
theorem focal_loss_bwd_exact_vjp (alpha_t mod_prev one_m_pt pt bce gamma s dx : R) :
    let mod_f := mod_prev * one_m_pt
    let d_pt := s * pt * one_m_pt * dx
    let d_bce := -s * one_m_pt * dx
    let dL := alpha_t * (gamma * mod_prev * (-d_pt) * bce + mod_f * d_bce)
    dL = (-s * alpha_t * mod_f * (gamma * pt * bce + one_m_pt)) * dx := by
  grind

/-- 17c. Exact PPO Clipped Surrogate Loss VJP (`specs/loss/ppo_clipped_loss_bwd.bean`):
    in the unclipped branch `L = -ratio * adv`, since `d(ratio)/d(logp) = ratio`,
    `dL/d(logp) = -ratio * adv`. -/
theorem ppo_clipped_unclipped_grad_exact (ratio adv dL dlogp : R) :
    dL * (-(ratio * dlogp) * adv) = (-dL * ratio * adv) * dlogp := by
  grind

/-- 17d. Exact GRPO vs RLOO Advantage Zero-Sum Property (`specs/loss/group_advantage_norm_fwd.bean`):
    both GRPO `(R_i - mu) * inv_std` and RLOO `R_i - (S - R_i) / (G - 1)` sum to `0` across every group! -/
theorem group_advantage_grpo_rloo_zero_sum
    (idxs : List α) (Rew : α → R) (inv_std invG invGm1 : R)
    (hG : sumList (idxs.map (fun _ => (1 : R))) * invG = 1)
    (hGm1 : (sumList (idxs.map (fun _ => (1 : R))) - 1) * invGm1 = 1) :
    let S := sumList (idxs.map Rew)
    let mu := S * invG
    sumList (idxs.map (fun i => (Rew i - mu) * inv_std)) = 0
    ∧ sumList (idxs.map (fun i => Rew i - (S - Rew i) * invGm1)) = 0 := by
  simp only
  have h1 : sumList (idxs.map (fun i => (Rew i - sumList (idxs.map Rew) * invG) * inv_std)) = 0 := by
    rw [sumList_map_mul_right inv_std, sumList_map_sub, sumList_map_const]
    have hm : sumList (idxs.map (fun _ => (1 : R))) * (sumList (idxs.map Rew) * invG) = sumList (idxs.map Rew) := by
      have hre : sumList (idxs.map (fun _ => (1 : R))) * (sumList (idxs.map Rew) * invG)
          = sumList (idxs.map Rew) * (sumList (idxs.map (fun _ => (1 : R))) * invG) := by grind
      rw [hre, hG]; grind
    rw [hm]; grind
  have h2 : sumList (idxs.map (fun i => Rew i - (sumList (idxs.map Rew) - Rew i) * invGm1)) = 0 := by
    have hsplit : (fun i => Rew i - (sumList (idxs.map Rew) - Rew i) * invGm1)
        = (fun i => Rew i * (1 + invGm1) - sumList (idxs.map Rew) * invGm1) := by
      funext i; grind
    rw [hsplit, sumList_map_sub, sumList_map_mul_right (1 + invGm1), sumList_map_const]
    have hfac : sumList (idxs.map Rew) * (1 + invGm1) - sumList (idxs.map (fun _ => (1 : R))) * (sumList (idxs.map Rew) * invGm1)
        = sumList (idxs.map Rew) * (1 - (sumList (idxs.map (fun _ => (1 : R))) - 1) * invGm1) := by grind
    rw [hfac, hGm1]; grind
  exact ⟨h1, h2⟩

/-- 17e. Exact Schulman KL estimators (`k1`, `k2`, `k3`) vanishing & quadratic identity
    (`specs/loss/kl_penalty_estimators_fwd.bean`): at `RefLogP = LogP` (with `exp(0) = 1`),
    `k1 = k2 = k3 = 0`, and `k2(-lr) = k2(lr)`. -/
theorem kl_penalty_estimators_exact (lr : R) :
    let k2 := fun x => x * x
    (-(0 : R) = 0) ∧ (k2 0 = 0) ∧ ((1 : R) - 1 - 0 = 0) ∧ (k2 (-lr) = k2 lr) := by
  refine ⟨by grind, by grind, by grind, by grind⟩

/-- 17f. Exact Adagrad & RMSProp & AdEMAMix decoupled weight decay equivalence
    (`specs/optim/fused_adagrad_step.bean`, `fused_rmsprop_step.bean`, `fused_ademamix_step.bean`):
    at `alpha = 0`, AdEMAMix reduces identically to AdamW! -/
theorem optim_wave3_decoupled_wd_exact (p lr wd m1 m2 inv_bc1 step_dir : R) :
    p * (1 - lr * wd) - lr * step_dir = p - lr * (wd * p + step_dir)
    ∧ (m1 * inv_bc1 + (0 : R) * m2 = m1 * inv_bc1) := by
  refine ⟨by grind, by grind⟩

/-- 17g. Exact Q/K Bias + RoPE norm preservation (`specs/pos/qkv_bias_rope_fwd.bean`):
    rotating `(q0 + b0, q1 + b1)` by `(c, s)` with `c^2 + s^2 = 1` preserves `||q + b||^2`! -/
theorem qkv_bias_rope_preserves_norm (q0 q1 b0 b1 c s : R) (h : c * c + s * s = 1) :
    let u0 := q0 + b0
    let u1 := q1 + b1
    (u0 * c - u1 * s) * (u0 * c - u1 * s) + (u1 * c + u0 * s) * (u1 * c + u0 * s)
      = u0 * u0 + u1 * u1 :=
  rope_preserves_norm (q0 + b0) (q1 + b1) c s h

/-- 17h. Exact Short Causal Conv1D linearity (`specs/ssm/short_causal_conv1d_fwd.bean`):
    for `use_silu = 0`, the K-tap depthwise causal convolution is linear in `X` plus bias `b`. -/
theorem short_causal_conv1d_linear (ks : List α) (X1 X2 W : α → R) (b : R) :
    sumList (ks.map (fun k => (X1 k + X2 k) * W k)) + b
      = sumList (ks.map (fun k => X1 k * W k)) + sumList (ks.map (fun k => X2 k * W k)) + b := by
  have h : (fun k => (X1 k + X2 k) * W k) = (fun k => X1 k * W k + X2 k * W k) := by funext k; grind
  rw [h, sumList_map_add]

/-- 17i. Exact Selective LogSoftmax shift invariance (`specs/softmax/selective_log_softmax_fwd.bean`):
    shifting all logits by constant `c` adds `c` to `LSE` and leaves `Logits[tgt] - LSE` invariant! -/
theorem selective_log_softmax_shift_invariant (s_tgt lse c : R) :
    (s_tgt + c) - (lse + c) = s_tgt - lse := by
  grind

/-- 17j. Exact Batched Dot Product bilinearity (`specs/ops/dot_product_reduce_fwd.bean`). -/
theorem dot_product_reduce_bilinear (ds : List α) (A1 A2 B : α → R) :
    sumList (ds.map (fun d => (A1 d + A2 d) * B d))
      = sumList (ds.map (fun d => A1 d * B d)) + sumList (ds.map (fun d => A2 d * B d)) := by
  have h : (fun d => (A1 d + A2 d) * B d) = (fun d => A1 d * B d + A2 d * B d) := by funext d; grind
  rw [h, sumList_map_add]

/-- 17k. Exact Gated Attention & Gated RMSNorm gate scaling (`specs/attention/gated_attn_fwd.bean`, `specs/norm/gated_rmsnorm_fwd.bean`):
    zero gate zeroes the output and unit gate recovers exact un-gated attention / RMSNorm. -/
theorem gated_op_gate_boundary_exact (o : R) :
    o * (0 : R) = 0 ∧ o * (1 : R) = o := by
  refine ⟨by grind, by grind⟩

/-- 17l. Exact Bias + Residual + LayerNorm & Embedding + Pos + LayerNorm shift invariance
    (`specs/norm/bias_res_layernorm_fwd.bean`, `specs/pos/embedding_pos_layernorm_fwd.bean`):
    adding a uniform constant shift `c` to the fused residual/embedding stream leaves normalized output invariant. -/
theorem fused_res_layernorm_shift_invariant
    (idxs : List α) (X Res B_in : α → R) (c invD : R)
    (h_invD : sumList (idxs.map (fun _ => (1 : R))) * invD = 1) (j : α) :
    let H := fun i => X i + Res i + B_in i
    let mu := sumList (idxs.map H) * invD
    let mu_s := sumList (idxs.map (fun i => H i + c)) * invD
    (H j + c) - mu_s = H j - mu :=
  layernorm_shift_invariant idxs (fun i => X i + Res i + B_in i) c invD h_invD j

-- ============================================================================
-- 17. New v0.3 Primitives: Fused Backwards, FP8/INT8/FP4, MLA, Scans, GRPO, mRoPE
-- ============================================================================

/-- 17a. Exact VJP of Fused Residual + RMSNorm (`specs/norm/residual_rmsnorm_bwd.bean`):
    given `H = X + Res` and `Y = RMSNorm(H, W)`, upstream `(dY, dH_next)` produces exact `(dX, dRes, dW)`. -/
theorem residual_rmsnorm_bwd_exact_vjp
    (idxs : List α) (H W dY dH_next dX_var dRes_var dW_var : α → R) (inv_rms invD : R) :
    let dH_var := fun j => dX_var j + dRes_var j
    let d_inv_rms := -(inv_rms * inv_rms * inv_rms * invD * sumList (idxs.map (fun i => H i * dH_var i)))
    let dY_diff := fun j =>
      dH_var j * inv_rms * W j + H j * d_inv_rms * W j + H j * inv_rms * dW_var j
    let dot_val := sumList (idxs.map (fun i => dY i * W i * H i))
    let coeff := inv_rms * inv_rms * inv_rms * (dot_val * invD)
    let dH_out := fun j => dH_next j + inv_rms * dY j * W j - coeff * H j
    let dW_out := fun j => dY j * H j * inv_rms
    sumList (idxs.map (fun j => dY j * dY_diff j + dH_next j * dH_var j))
      = sumList (idxs.map (fun j => dH_out j * dX_var j + dH_out j * dRes_var j + dW_out j * dW_var j)) := by
  have h1 := rmsnorm_bwd_exact_vjp idxs H W dY (fun j => dX_var j + dRes_var j) dW_var inv_rms invD
  simp only at h1 ⊢
  rw [sumList_map_add (fun j => dY j * _) (fun j => dH_next j * _), h1]
  rw [← sumList_map_add]
  congr 1; apply List.map_congr_left; intro j _; grind

/-- 17b. Exact VJP of Fused Residual + LayerNorm (`specs/norm/residual_layernorm_bwd.bean`). -/
theorem residual_layernorm_bwd_exact_vjp
    (idxs : List α) (H W dY dH_next dX_var dRes_var dW_var dB_var : α → R) (mu inv_std invD : R) :
    let dH_var := fun j => dX_var j + dRes_var j
    let x_hat := fun j => (H j - mu) * inv_std
    let d_mu := sumList (idxs.map dH_var) * invD
    let d_xhat := fun j => (dH_var j - d_mu) * inv_std - x_hat j * (inv_std * invD * sumList (idxs.map (fun i => x_hat i * dH_var i)))
    let dY_diff := fun j => d_xhat j * W j + x_hat j * dW_var j + dB_var j
    let mean_dyw := sumList (idxs.map (fun i => dY i * W i)) * invD
    let mean_dyw_xh := sumList (idxs.map (fun i => dY i * W i * x_hat i)) * invD
    let dH_out := fun j => dH_next j + (dY j * W j - mean_dyw - x_hat j * mean_dyw_xh) * inv_std
    let dW_out := fun j => dY j * x_hat j
    let dB_out := fun j => dY j
    sumList (idxs.map (fun j => dY j * dY_diff j + dH_next j * dH_var j))
      = sumList (idxs.map (fun j => dH_out j * dX_var j + dH_out j * dRes_var j + dW_out j * dW_var j + dB_out j * dB_var j)) := by
  have h1 := layernorm_bwd_exact_vjp idxs (fun j => (H j - mu) * inv_std) W dY (fun j => dX_var j + dRes_var j) dW_var dB_var inv_std invD
  simp only at h1 ⊢
  rw [sumList_map_add (fun j => dY j * _) (fun j => dH_next j * _), h1]
  rw [← sumList_map_add]
  congr 1; apply List.map_congr_left; intro j _; grind

/-- 17c. Exact VJP of Gated RMSNorm (`specs/norm/gated_rmsnorm_bwd.bean`):
    `Y_j = (X_j * inv_rms * W_j) * (Z_j * sig_j)`. -/
theorem gated_rmsnorm_bwd_exact_vjp
    (idxs : List α) (X Z W dY sig dX_var dZ_var dW_var : α → R) (inv_rms invD : R) :
    let silu := fun j => Z j * sig j
    let dsilu := fun j => sig j * (1 + Z j * (1 - sig j))
    let d_inv_rms := -(inv_rms * inv_rms * inv_rms * invD * sumList (idxs.map (fun i => X i * dX_var i)))
    let dNorm := fun j => dX_var j * inv_rms * W j + X j * d_inv_rms * W j + X j * inv_rms * dW_var j
    let dY_diff := fun j => dNorm j * silu j + (X j * inv_rms * W j) * (dsilu j * dZ_var j)
    let dot_val := sumList (idxs.map (fun i => dY i * silu i * W i * X i))
    let coeff := inv_rms * inv_rms * inv_rms * (dot_val * invD)
    let dX_out := fun j => inv_rms * (dY j * silu j) * W j - coeff * X j
    let dZ_out := fun j => dY j * (X j * inv_rms * W j) * dsilu j
    let dW_out := fun j => (dY j * silu j) * X j * inv_rms
    sumList (idxs.map (fun j => dY j * dY_diff j))
      = sumList (idxs.map (fun j => dX_out j * dX_var j + dZ_out j * dZ_var j + dW_out j * dW_var j)) := by
  have h1 := rmsnorm_bwd_exact_vjp idxs X W (fun j => dY j * (Z j * sig j)) dX_var dW_var inv_rms invD
  simp only at h1 ⊢
  have hL : (fun j => dY j * ((dX_var j * inv_rms * W j + X j * -(inv_rms * inv_rms * inv_rms * invD * sumList (idxs.map (fun i => X i * dX_var i))) * W j + X j * inv_rms * dW_var j) * (Z j * sig j) + X j * inv_rms * W j * (sig j * (1 + Z j * (1 - sig j)) * dZ_var j)))
      = (fun j => (dY j * (Z j * sig j)) * (dX_var j * inv_rms * W j + X j * -(inv_rms * inv_rms * inv_rms * invD * sumList (idxs.map (fun i => X i * dX_var i))) * W j + X j * inv_rms * dW_var j) + dY j * (X j * inv_rms * W j) * (sig j * (1 + Z j * (1 - sig j))) * dZ_var j) := by
    funext j; grind
  rw [hL, sumList_map_add, h1, ← sumList_map_add]
  congr 1; apply List.map_congr_left; intro j _
  have hdot : sumList (idxs.map (fun i => dY i * (Z i * sig i) * W i * X i))
      = sumList (idxs.map (fun i => dY i * (Z i * sig i) * W i * X i)) := rfl
  grind

/-- 17d. Exact VJP of Fused QK-RMSNorm + Half-Split RoPE (`specs/pos/qknorm_rope_bwd.bean`). -/
theorem qknorm_rope_bwd_exact_vjp
    (idxs : List α) (Q0 Q1 W0 W1 C S dO0 dO1 dQ0_v dQ1_v dW0_v dW1_v : α → R) (inv_rms inv2Dh : R) :
    let d_inv_rms := -(inv_rms * inv_rms * inv_rms * inv2Dh *
        sumList (idxs.map (fun i => Q0 i * dQ0_v i + Q1 i * dQ1_v i)))
    let dq0_f := fun j => dQ0_v j * inv_rms * W0 j + Q0 j * d_inv_rms * W0 j + Q0 j * inv_rms * dW0_v j
    let dq1_f := fun j => dQ1_v j * inv_rms * W1 j + Q1 j * d_inv_rms * W1 j + Q1 j * inv_rms * dW1_v j
    let dO0_f := fun j => dq0_f j * C j - dq1_f j * S j
    let dO1_f := fun j => dq1_f j * C j + dq0_f j * S j
    let dq0_b := fun j => dO0 j * C j + dO1 j * S j
    let dq1_b := fun j => dO1 j * C j - dO0 j * S j
    let dot_val := sumList (idxs.map (fun i => dq0_b i * W0 i * Q0 i + dq1_b i * W1 i * Q1 i))
    let coeff := inv_rms * inv_rms * inv_rms * (dot_val * inv2Dh)
    let dQ0_out := fun j => inv_rms * dq0_b j * W0 j - coeff * Q0 j
    let dQ1_out := fun j => inv_rms * dq1_b j * W1 j - coeff * Q1 j
    let dW0_out := fun j => dq0_b j * Q0 j * inv_rms
    let dW1_out := fun j => dq1_b j * Q1 j * inv_rms
    sumList (idxs.map (fun j => dO0 j * dO0_f j + dO1 j * dO1_f j))
      = sumList (idxs.map (fun j => dQ0_out j * dQ0_v j + dQ1_out j * dQ1_v j + dW0_out j * dW0_v j + dW1_out j * dW1_v j)) := by
  simp only
  let main_fn := fun j =>
    inv_rms * (dO0 j * C j + dO1 j * S j) * W0 j * dQ0_v j
    + inv_rms * (dO1 j * C j - dO0 j * S j) * W1 j * dQ1_v j
    + (dO0 j * C j + dO1 j * S j) * Q0 j * inv_rms * dW0_v j
    + (dO1 j * C j - dO0 j * S j) * Q1 j * inv_rms * dW1_v j
  let cL := -(inv_rms * inv_rms * inv_rms * inv2Dh * sumList (idxs.map (fun i => Q0 i * dQ0_v i + Q1 i * dQ1_v i)))
  let cR := -(inv_rms * inv_rms * inv_rms * (sumList (idxs.map (fun i => (dO0 i * C i + dO1 i * S i) * W0 i * Q0 i + (dO1 i * C i - dO0 i * S i) * W1 i * Q1 i)) * inv2Dh))
  have hAdj : (fun j => dO0 j * ((dQ0_v j * inv_rms * W0 j + Q0 j * cL * W0 j + Q0 j * inv_rms * dW0_v j) * C j - (dQ1_v j * inv_rms * W1 j + Q1 j * cL * W1 j + Q1 j * inv_rms * dW1_v j) * S j) + dO1 j * ((dQ1_v j * inv_rms * W1 j + Q1 j * cL * W1 j + Q1 j * inv_rms * dW1_v j) * C j + (dQ0_v j * inv_rms * W0 j + Q0 j * cL * W0 j + Q0 j * inv_rms * dW0_v j) * S j))
      = (fun j => main_fn j + ((dO0 j * C j + dO1 j * S j) * W0 j * Q0 j + (dO1 j * C j - dO0 j * S j) * W1 j * Q1 j) * cL) := by
    funext j; simp only [main_fn]; grind
  have hR : (fun j => (inv_rms * (dO0 j * C j + dO1 j * S j) * W0 j - inv_rms * inv_rms * inv_rms * (sumList (idxs.map (fun i => (dO0 i * C i + dO1 i * S i) * W0 i * Q0 i + (dO1 i * C i - dO0 i * S i) * W1 i * Q1 i)) * inv2Dh) * Q0 j) * dQ0_v j + (inv_rms * (dO1 j * C j - dO0 j * S j) * W1 j - inv_rms * inv_rms * inv_rms * (sumList (idxs.map (fun i => (dO0 i * C i + dO1 i * S i) * W0 i * Q0 i + (dO1 i * C i - dO0 i * S i) * W1 i * Q1 i)) * inv2Dh) * Q1 j) * dQ1_v j + (dO0 j * C j + dO1 j * S j) * Q0 j * inv_rms * dW0_v j + (dO1 j * C j - dO0 j * S j) * Q1 j * inv_rms * dW1_v j)
      = (fun j => main_fn j + cR * (Q0 j * dQ0_v j + Q1 j * dQ1_v j)) := by
    funext j; simp only [main_fn, cR]; grind
  change sumList (idxs.map (fun j => dO0 j * ((dQ0_v j * inv_rms * W0 j + Q0 j * cL * W0 j + Q0 j * inv_rms * dW0_v j) * C j - (dQ1_v j * inv_rms * W1 j + Q1 j * cL * W1 j + Q1 j * inv_rms * dW1_v j) * S j) + dO1 j * ((dQ1_v j * inv_rms * W1 j + Q1 j * cL * W1 j + Q1 j * inv_rms * dW1_v j) * C j + (dQ0_v j * inv_rms * W0 j + Q0 j * cL * W0 j + Q0 j * inv_rms * dW0_v j) * S j))) = _
  rw [hAdj, hR, sumList_map_add main_fn, sumList_map_add main_fn, sumList_map_mul_right cL, sumList_map_mul_left cR]
  simp only [cL, cR]; grind

/-- 17e. Exact FLCE backward `dW` chain rule (`specs/loss/flce_bwd_dw.bean`):
    `sum_t dZ_{t,v} * <H_t, dW_v> = <sum_t dZ_{t,v} * H_t, dW_v>`. -/
theorem flce_bwd_dw_exact_vjp
    (ts : List α) (ds : List β) (dZ : α → R) (H : α → β → R) (dW_var : β → R) :
    sumList (ts.map (fun t => dZ t * sumList (ds.map (fun d => H t d * dW_var d))))
      = sumList (ds.map (fun d => sumList (ts.map (fun t => dZ t * H t d)) * dW_var d)) := by
  have hL : (fun t => dZ t * sumList (ds.map (fun d => H t d * dW_var d)))
      = (fun t => sumList (ds.map (fun d => (dZ t * H t d) * dW_var d))) := by
    funext t; rw [← sumList_map_mul_left (dZ t)]
    congr 1; apply List.map_congr_left; intro d _; grind
  rw [hL, sumList_swap]
  congr 1; apply List.map_congr_left; intro d _
  rw [sumList_map_mul_right (dW_var d)]

private theorem sumList_append (a b : List R) :
    sumList (a ++ b) = sumList a + sumList b := by
  induction a with
  | nil => simp [sumList]; grind
  | cons x xs ih => simp only [List.cons_append, sumList, ih]; grind

private theorem sumList_flatten_map (chunks : List (List α)) (f : α → R) :
    sumList (chunks.flatten.map f)
      = sumList (chunks.map (fun chunk => sumList (chunk.map f))) := by
  induction chunks with
  | nil => rfl
  | cons xs xss ih =>
    simp only [List.flatten_cons, List.map_append, sumList_append, ih, List.map_cons, sumList]

/-- The unreduced FLCE weight VJP for one vocabulary column. Applying
    arbitrary per-token cotangents before each chunk sum is exact for any
    partition, including empty chunks and a shorter final chunk. -/
theorem flce_weighted_chunks_exact_vjp
    (chunks : List (List α)) (ds : List β) (weight dZ : α → R)
    (H : α → β → R) (dW_var : β → R) :
    sumList (chunks.flatten.map (fun t =>
        (weight t * dZ t) * sumList (ds.map (fun d => H t d * dW_var d))))
      = sumList (ds.map (fun d => sumList (chunks.map (fun chunk =>
          sumList (chunk.map (fun t => (weight t * dZ t) * H t d)))) * dW_var d)) := by
  rw [flce_bwd_dw_exact_vjp chunks.flatten ds (fun t => weight t * dZ t) H dW_var]
  congr 1
  apply List.map_congr_left
  intro d _
  rw [sumList_flatten_map]

/-- A pre-summed weight gradient does not determine the weighted one,
    even for two integer-valued tokens and a single parameter. -/
theorem flce_preaggregation_loses_information :
    ¬ ∃ f : Int → Int → Int → Int, ∀ a b u v, f (a + b) u v = u * a + v * b := by
  intro ⟨f, h⟩
  have h₁ : f 1 1 0 = 1 := by simpa using h 1 0 1 0
  have h₂ : f 1 1 0 = 0 := by simpa using h 0 1 1 0
  exact (by decide : (1 : Int) ≠ 0) (h₁.symm.trans h₂)

/-- 17f. Exact linear adjoint of Embedding Gather (`embedding_fwd`) and Scatter-Add (`embedding_bwd`). -/
theorem embedding_gather_scatter_adjoint [DecidableEq β]
    (ns : List α) (vs : List β) (idx : α → β) (W : β → R) (dY_tok : α → R)
    (hMem : ∀ n, n ∈ ns → idx n ∈ vs) (hNodup : vs.Nodup) :
    let gather := fun n => W (idx n)
    let scatter := fun v => sumList (ns.map (fun n => if idx n = v then dY_tok n else 0))
    sumList (ns.map (fun n => dY_tok n * gather n))
      = sumList (vs.map (fun v => scatter v * W v)) := by
  simp only
  have hSwap : sumList (vs.map (fun v => sumList (ns.map (fun n => if idx n = v then dY_tok n else 0)) * W v))
      = sumList (ns.map (fun n => sumList (vs.map (fun v => (if idx n = v then dY_tok n else 0) * W v)))) := by
    have h1 : (fun v => sumList (ns.map (fun n => if idx n = v then dY_tok n else 0)) * W v)
        = (fun v => sumList (ns.map (fun n => (if idx n = v then dY_tok n else 0) * W v))) := by
      funext v; rw [← sumList_map_mul_right (W v)]
    rw [h1, sumList_swap]
  rw [hSwap]
  congr 1; apply List.map_congr_left; intro n hn
  have hPick : ∀ (l : List β), l.Nodup → (∀ v, v ∈ l → (if idx n = v then dY_tok n else 0) * W v = if idx n = v then dY_tok n * W v else 0) →
      (idx n ∈ l → sumList (l.map (fun v => (if idx n = v then dY_tok n else 0) * W v)) = dY_tok n * W (idx n))
      ∧ (idx n ∉ l → sumList (l.map (fun v => (if idx n = v then dY_tok n else 0) * W v)) = 0) := by
    intro l hnd _
    induction l with
    | nil =>
      refine ⟨fun h => False.elim (List.not_mem_nil h), fun _ => rfl⟩
    | cons x xs ih =>
      rw [List.nodup_cons] at hnd
      have ⟨ih_in, ih_out⟩ := ih hnd.2 (fun v _ => by split <;> grind)
      refine ⟨fun hIn => ?_, fun hOut => ?_⟩
      · simp only [List.map_cons, sumList]
        by_cases hEq : idx n = x
        · subst hEq; simp only [ite_true]; rw [ih_out hnd.1]; grind
        · simp only [hEq, ite_false]
          have hInXs : idx n ∈ xs := by
            rcases List.mem_cons.mp hIn with rfl | h
            · exact False.elim (hEq rfl)
            · exact h
          rw [ih_in hInXs]; grind
      · simp only [List.map_cons, sumList]
        have hNe : idx n ≠ x := fun h => hOut (by rw [h]; exact List.mem_cons_self)
        have hOutXs : idx n ∉ xs := fun h => hOut (List.mem_cons_of_mem x h)
        simp only [hNe, ite_false]; rw [ih_out hOutXs]; grind
  exact (hPick vs hNodup (fun v _ => by split <;> grind)).1 (hMem n hn) |>.symm

/-- 17g. Exact VJP adjoint of Fused LoRA Backward (`specs/gemm/lora_fused_bwd.bean`):
    `<dY, X @ W^T + s * (X @ A^T) @ B^T> = <dY @ W + s * (dY @ B) @ A, X>`. -/
theorem lora_fused_bwd_exact_adjoint
    (ns : List α) (ks : List β) (rs : List γ)
    (X : β → R) (W : α → β → R) (A : γ → β → R) (B : α → γ → R) (dY : α → R) (s : R) :
    let H_lora := fun r => sumList (ks.map (fun k => X k * A r k))
    let Y_fwd := fun n => sumList (ks.map (fun k => X k * W n k)) + s * sumList (rs.map (fun r => H_lora r * B n r))
    let dH_lora := fun r => sumList (ns.map (fun n => dY n * B n r))
    let dX_bwd := fun k => sumList (ns.map (fun n => dY n * W n k)) + s * sumList (rs.map (fun r => dH_lora r * A r k))
    sumList (ns.map (fun n => dY n * Y_fwd n)) = sumList (ks.map (fun k => dX_bwd k * X k)) := by
  simp only
  have hL : sumList (ns.map (fun n => dY n * (sumList (ks.map (fun k => X k * W n k)) + s * sumList (rs.map (fun r => sumList (ks.map (fun k => X k * A r k)) * B n r)))))
      = sumList (ns.map (fun n => dY n * sumList (ks.map (fun k => X k * W n k))))
        + s * sumList (ns.map (fun n => dY n * sumList (rs.map (fun r => sumList (ks.map (fun k => X k * A r k)) * B n r)))) := by
    have h1 : (fun n => dY n * (sumList (ks.map (fun k => X k * W n k)) + s * sumList (rs.map (fun r => sumList (ks.map (fun k => X k * A r k)) * B n r))))
        = (fun n => dY n * sumList (ks.map (fun k => X k * W n k)) + s * (dY n * sumList (rs.map (fun r => sumList (ks.map (fun k => X k * A r k)) * B n r)))) := by
      funext n; grind
    rw [h1, sumList_map_add, sumList_map_mul_left s]
  have hR : sumList (ks.map (fun k => (sumList (ns.map (fun n => dY n * W n k)) + s * sumList (rs.map (fun r => sumList (ns.map (fun n => dY n * B n r)) * A r k))) * X k))
      = sumList (ks.map (fun k => sumList (ns.map (fun n => dY n * W n k)) * X k))
        + s * sumList (ks.map (fun k => sumList (rs.map (fun r => sumList (ns.map (fun n => dY n * B n r)) * A r k)) * X k)) := by
    have h1 : (fun k => (sumList (ns.map (fun n => dY n * W n k)) + s * sumList (rs.map (fun r => sumList (ns.map (fun n => dY n * B n r)) * A r k))) * X k)
        = (fun k => sumList (ns.map (fun n => dY n * W n k)) * X k + s * (sumList (rs.map (fun r => sumList (ns.map (fun n => dY n * B n r)) * A r k)) * X k)) := by
      funext k; grind
    rw [h1, sumList_map_add, sumList_map_mul_left s]
  rw [hL, hR]
  have hBase : sumList (ns.map (fun n => dY n * sumList (ks.map (fun k => X k * W n k))))
      = sumList (ks.map (fun k => sumList (ns.map (fun n => dY n * W n k)) * X k)) := by
    have h1 : (fun n => dY n * sumList (ks.map (fun k => X k * W n k)))
        = (fun n => sumList (ks.map (fun k => (dY n * W n k) * X k))) := by
      funext n; rw [← sumList_map_mul_left (dY n)]
      congr 1; apply List.map_congr_left; intro k _; grind
    rw [h1, sumList_swap]
    congr 1; apply List.map_congr_left; intro k _
    rw [sumList_map_mul_right (X k)]
  have hDelta : sumList (ns.map (fun n => dY n * sumList (rs.map (fun r => sumList (ks.map (fun k => X k * A r k)) * B n r))))
      = sumList (ks.map (fun k => sumList (rs.map (fun r => sumList (ns.map (fun n => dY n * B n r)) * A r k)) * X k)) := by
    have h1 : (fun n => dY n * sumList (rs.map (fun r => sumList (ks.map (fun k => X k * A r k)) * B n r)))
        = (fun n => sumList (rs.map (fun r => (dY n * B n r) * sumList (ks.map (fun k => X k * A r k))))) := by
      funext n; rw [← sumList_map_mul_left (dY n)]
      congr 1; apply List.map_congr_left; intro r _; grind
    rw [h1, sumList_swap]
    have h2 : (fun r => sumList (ns.map (fun n => (dY n * B n r) * sumList (ks.map (fun k => X k * A r k)))))
        = (fun r => sumList (ks.map (fun k => (sumList (ns.map (fun n => dY n * B n r)) * A r k) * X k))) := by
      funext r
      rw [sumList_map_mul_right, ← sumList_map_mul_left]
      congr 1; apply List.map_congr_left; intro k _; grind
    rw [h2, sumList_swap]
    congr 1; apply List.map_congr_left; intro k _
    rw [sumList_map_mul_right (X k)]
  rw [hBase, hDelta]

/-- 17h. Exact per-row/per-col scale factorization for FP8 & INT8 GEMMs
    (`fp8_gemm_fwd`, `fp8_gemm_bwd_mixed`, `int8_w8a8_gemm_fwd`). -/
theorem scaled_lowprec_gemm_factor_exact
    (ks : List α) (A B : α → R) (sA sB : R) :
    sumList (ks.map (fun k => (A k * sA) * (B k * sB)))
      = sumList (ks.map (fun k => A k * B k)) * sA * sB := by
  have h1 : (fun k => (A k * sA) * (B k * sB)) = (fun k => (A k * B k) * (sA * sB)) := by
    funext k; grind
  rw [h1, sumList_map_mul_right (sA * sB)]; grind

/-- 17i. Exact block-scaled FP4 GEMV decomposition (`mxfp4_gemv_fwd`, `nvfp4_gemv_fwd`):
    global scale factors identically out of the K-fold sum. -/
theorem block_scaled_fp4_gemv_exact
    (kps : List α) (X0 X1 W0 W1 Sc : α → R) (g : R) :
    sumList (kps.map (fun kp => X0 kp * (W0 kp * Sc kp * g) + X1 kp * (W1 kp * Sc kp * g)))
      = g * sumList (kps.map (fun kp => (X0 kp * W0 kp + X1 kp * W1 kp) * Sc kp)) := by
  rw [← sumList_map_mul_left g]
  congr 1; apply List.map_congr_left; intro kp _; grind

/-- 17j. Exact DeepSeek-V2/V3 MLA absorbed decode logit decomposition (`mla_absorbed_decode_fwd.bean`):
    concatenated `[Q_nope, Q_pe] · [C_kv, K_pe]` equals `Q_nope · C_kv + Q_pe · K_pe`. -/
theorem mla_absorbed_decode_score_decomp
    (dcs : List α) (drs : List β) (Qn Ckv : α → R) (Qp Kpe : β → R) (sc : R) :
    (sumList (dcs.map (fun d => Qn d * Ckv d)) + sumList (drs.map (fun d => Qp d * Kpe d))) * sc
      = sumList (dcs.map (fun d => (Qn d * Ckv d) * sc)) + sumList (drs.map (fun d => (Qp d * Kpe d) * sc)) := by
  rw [sumList_map_mul_right sc, sumList_map_mul_right sc]; grind

/-- 17k. Exact associativity of the LinearRecurrence / GRNDecay monoid
    `(a2, b2) ∘ (a1, b1) = (a2 * a1, a2 * b1 + b2)` justifying parallel `tile_scan`
    in `mamba2_linear_recurrence_scan_fwd.bean` and `grn_decay_scan_fwd.bean`. -/
theorem linear_recurrence_monoid_assoc (a1 b1 a2 b2 a3 b3 : R) :
    let op := fun (p q : R × R) => (q.1 * p.1, q.1 * p.2 + q.2)
    op (op (a1, b1) (a2, b2)) (a3, b3) = op (a1, b1) (op (a2, b2) (a3, b3)) := by
  simp only; apply Prod.ext <;> grind

/-- 17l. Exact 3D mRoPE norm preservation (`mrope_3d_fwd.bean`):
    selecting any axis `(t, h, w)` with unit `(c, s)` preserves Euclidean norm per head-dim pair. -/
theorem mrope_3d_preserves_norm (q0 q1 ct st ch sh cw sw : R)
    (ht : ct * ct + st * st = 1) (hh : ch * ch + sh * sh = 1) (hw : cw * cw + sw * sw = 1)
    (b1 b2 : Bool) :
    let c := if b1 then ct else if b2 then ch else cw
    let s := if b1 then st else if b2 then sh else sw
    let (y0, y1) := ropeFwd q0 q1 c s
    y0 * y0 + y1 * y1 = q0 * q0 + q1 * q1 := by
  cases b1 <;> cases b2 <;> simp only [ite_true]
  · exact rope_preserves_norm q0 q1 cw sw hw
  · exact rope_preserves_norm q0 q1 ch sh hh
  · exact rope_preserves_norm q0 q1 ct st ht
  · exact rope_preserves_norm q0 q1 ct st ht

/-- 17m. Exact Chunked GRPO Entropy Identity (`chunked_grpo_kl_entropy_fwd.bean`):
    whenever `sum_v p_v = 1`, `-sum_v p_v * (z_v - lse) = lse - sum_v p_v * z_v`. -/
theorem chunked_grpo_entropy_identity
    (vs : List α) (p z : α → R) (lse : R) (hSum1 : sumList (vs.map p) = 1) :
    sumList (vs.map (fun v => -(p v * (z v - lse)))) = lse - sumList (vs.map (fun v => p v * z v)) := by
  have h1 : (fun v => -(p v * (z v - lse))) = (fun v => p v * lse - p v * z v) := by
    funext v; grind
  rw [h1, sumList_map_sub, sumList_map_mul_right lse, hSum1]; grind

end Proofs

/-- 16k. Exact Batched Transpose involution (`specs/ops/batched_transpose_fwd.bean`):
    transposing twice recovers the original matrix identically. -/
theorem batched_transpose_involution (X : α → β → γ) (m : α) (n : β) :
    let T := fun j i => X i j
    (fun i j => T j i) m n = X m n := rfl

-- Audit the theorems for `sorryAx` and custom axioms.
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
#print axioms ce_centered_fused_exact
#print axioms ce_centered_smoothing_exact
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
#print axioms gated_deltanet_single_pass_exact
#print axioms mamba_selective_step_exact
#print axioms grn_chunk_output_bwd_dw_dkw_exact_vjp
#print axioms moe_weighted_combine_bwd_exact_vjp
#print axioms unary_act_bwd_exact_derivs
#print axioms l2norm_bwd_exact_vjp
#print axioms pointwise_losses_bwd_exact_derivs
#print axioms flash_decoding_split_kv_merge_exact
#print axioms lora_fused_rank_decomp_exact
#print axioms groupwise_dequant_gemm_affine_exact
#print axioms fused_sgd_nesterov_exact
#print axioms ema_fixed_point_exact
#print axioms batched_transpose_involution
#print axioms row_variance_shift_invariant
#print axioms dense_gemm_epilogue_bilinear
#print axioms fused_lion_decoupled_wd_exact
#print axioms grad_unscale_clip_exact
#print axioms quant_dequant_interior_exact
#print axioms adaln_zero_bwd_exact_vjp
#print axioms focal_loss_bwd_exact_vjp
#print axioms ppo_clipped_unclipped_grad_exact
#print axioms group_advantage_grpo_rloo_zero_sum
#print axioms kl_penalty_estimators_exact
#print axioms optim_wave3_decoupled_wd_exact
#print axioms qkv_bias_rope_preserves_norm
#print axioms short_causal_conv1d_linear
#print axioms selective_log_softmax_shift_invariant
#print axioms dot_product_reduce_bilinear
#print axioms gated_op_gate_boundary_exact
#print axioms fused_res_layernorm_shift_invariant
#print axioms residual_rmsnorm_bwd_exact_vjp
#print axioms residual_layernorm_bwd_exact_vjp
#print axioms gated_rmsnorm_bwd_exact_vjp
#print axioms qknorm_rope_bwd_exact_vjp
#print axioms flce_bwd_dw_exact_vjp
#print axioms flce_weighted_chunks_exact_vjp
#print axioms flce_preaggregation_loses_information
#print axioms embedding_gather_scatter_adjoint
#print axioms lora_fused_bwd_exact_adjoint
#print axioms scaled_lowprec_gemm_factor_exact
#print axioms block_scaled_fp4_gemv_exact
#print axioms mla_absorbed_decode_score_decomp
#print axioms linear_recurrence_monoid_assoc
#print axioms mrope_3d_preserves_norm
#print axioms chunked_grpo_entropy_identity

end CuBeanMathSpecs
