import Noether
import Noether.Generated.NormalsOfAClosedCurveCancel

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: normals_of_a_closed_curve_cancel_is_zero stmt-hash=4591948a4d43
theorem normals_of_a_closed_curve_cancel_is_zero (corners0 : ℝ) (corners1 : ℝ) (corners2 : ℝ) (corners3 : ℝ) (corners4 : ℝ) (corners5 : ℝ) (wind0 : ℝ) (wind1 : ℝ) (hdom0 : ((if (decide ((((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) else (1 : ℝ))) ≥ 0) (hdom1 : ((if (decide ((if (decide ((((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) > (0 : ℝ))) then (if (decide ((((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) else (1 : ℝ))) ≠ 0) (hdom2 : ((if (decide ((((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) else (1 : ℝ))) ≥ 0) (hdom3 : ((if (decide ((if (decide ((((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) > (0 : ℝ))) then (if (decide ((((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) else (1 : ℝ))) ≠ 0) (hdom4 : ((if (decide ((((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) else (1 : ℝ))) ≥ 0) (hdom5 : ((if (decide ((if (decide ((((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) > (0 : ℝ))) then (if (decide ((((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) else (1 : ℝ))) ≠ 0) :
    (((((if (decide ((((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) * (1 : ℝ)) * ((((fun x => -x) ((corners3 - corners1) / (if (decide ((if (decide ((((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) > (0 : ℝ))) then (if (decide ((((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) else (1 : ℝ)))) * wind0) + (((corners2 - corners0) / (if (decide ((if (decide ((((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) > (0 : ℝ))) then (if (decide ((((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners2 - corners0) ^ (2 : ℕ)) + ((corners3 - corners1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) else (1 : ℝ))) * wind1))) + (((if (decide ((((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) * (1 : ℝ)) * ((((fun x => -x) ((corners5 - corners3) / (if (decide ((if (decide ((((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) > (0 : ℝ))) then (if (decide ((((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) else (1 : ℝ)))) * wind0) + (((corners4 - corners2) / (if (decide ((if (decide ((((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) > (0 : ℝ))) then (if (decide ((((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners4 - corners2) ^ (2 : ℕ)) + ((corners5 - corners3) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) else (1 : ℝ))) * wind1)))) + (((if (decide ((((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) * (1 : ℝ)) * ((((fun x => -x) ((corners1 - corners5) / (if (decide ((if (decide ((((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) > (0 : ℝ))) then (if (decide ((((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) else (1 : ℝ)))) * wind0) + (((corners0 - corners4) / (if (decide ((if (decide ((((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) > (0 : ℝ))) then (if (decide ((((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) > (0 : ℝ))) then (((corners0 - corners4) ^ (2 : ℕ)) + ((corners1 - corners5) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) else (1 : ℝ))) * wind1)))) = (0 : ℝ) := by
  -- the length of an edge (a, b) times its unit vector is the edge
  have scaled : ∀ a b : ℝ,
      (if decide (a ^ 2 + b ^ 2 > 0) = true then
        √(if decide (a ^ 2 + b ^ 2 > 0) = true then a ^ 2 + b ^ 2 else 1) else 0) *
      (a / if decide ((if decide (a ^ 2 + b ^ 2 > 0) = true then
        √(if decide (a ^ 2 + b ^ 2 > 0) = true then a ^ 2 + b ^ 2 else 1) else 0) > 0) = true
        then (if decide (a ^ 2 + b ^ 2 > 0) = true then
          √(if decide (a ^ 2 + b ^ 2 > 0) = true then a ^ 2 + b ^ 2 else 1) else 0)
        else 1) = a := by
    intro a b
    by_cases h : a ^ 2 + b ^ 2 > 0
    · have root := Real.sqrt_pos.mpr h
      simp only [h, decide_true, reduceIte, gt_iff_lt.mpr root]
      exact mul_div_cancel₀ a root.ne'
    · have : a = 0 := by nlinarith [sq_nonneg a, sq_nonneg b]
      simp only [h, decide_false, Bool.false_eq_true, reduceIte, this]
      norm_num
  have across : ∀ a b : ℝ,
      (if decide (a ^ 2 + b ^ 2 > 0) = true then
        √(if decide (a ^ 2 + b ^ 2 > 0) = true then a ^ 2 + b ^ 2 else 1) else 0) *
      (b / if decide ((if decide (a ^ 2 + b ^ 2 > 0) = true then
        √(if decide (a ^ 2 + b ^ 2 > 0) = true then a ^ 2 + b ^ 2 else 1) else 0) > 0) = true
        then (if decide (a ^ 2 + b ^ 2 > 0) = true then
          √(if decide (a ^ 2 + b ^ 2 > 0) = true then a ^ 2 + b ^ 2 else 1) else 0)
        else 1) = b := by
    intro a b
    have := scaled b a
    rwa [add_comm (b ^ 2) (a ^ 2)] at this
  beta_reduce
  linear_combination
    wind1 * scaled (corners2 - corners0) (corners3 - corners1) -
    wind0 * across (corners2 - corners0) (corners3 - corners1) +
    wind1 * scaled (corners4 - corners2) (corners5 - corners3) -
    wind0 * across (corners4 - corners2) (corners5 - corners3) +
    wind1 * scaled (corners0 - corners4) (corners1 - corners5) -
    wind0 * across (corners0 - corners4) (corners1 - corners5)

end Noether.Generated
