import Noether
import Noether.Generated.LineIntegralOfAGradientIsTheDifference

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: line_integral_of_a_gradient_is_the_difference_is_zero stmt-hash=6df301267b77
theorem line_integral_of_a_gradient_is_the_difference_is_zero (ends0 : ℝ) (ends1 : ℝ) (ends2 : ℝ) (ends3 : ℝ) (k0 : ℝ) (k1 : ℝ) (hdom0 : ((if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) else (1 : ℝ))) ≥ 0) (hdom1 : ((if (decide ((if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) > (0 : ℝ))) then (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) else (1 : ℝ))) ≠ 0) :
    (((((if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) * (0.5 : ℝ)) * ((((ends2 - ends0) / (if (decide ((if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) > (0 : ℝ))) then (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) else (1 : ℝ))) * k0) + (((fun x => -x) ((fun x => -x) ((ends3 - ends1) / (if (decide ((if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) > (0 : ℝ))) then (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) else (1 : ℝ))))) * k1))) + (((if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) * (0.5 : ℝ)) * ((((ends2 - ends0) / (if (decide ((if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) > (0 : ℝ))) then (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) else (1 : ℝ))) * k0) + (((fun x => -x) ((fun x => -x) ((ends3 - ends1) / (if (decide ((if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) > (0 : ℝ))) then (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (Real.sqrt (if (decide ((((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) > (0 : ℝ))) then (((ends2 - ends0) ^ (2 : ℕ)) + ((ends3 - ends1) ^ (2 : ℕ))) else (1 : ℝ))) else (0 : ℝ)) else (1 : ℝ))))) * k1)))) - ((k0 * (ends2 - ends0)) + (k1 * (ends3 - ends1)))) = (0 : ℝ) := by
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
  linear_combination k0 * scaled (ends2 - ends0) (ends3 - ends1) +
    k1 * across (ends2 - ends0) (ends3 - ends1)

end Noether.Generated
