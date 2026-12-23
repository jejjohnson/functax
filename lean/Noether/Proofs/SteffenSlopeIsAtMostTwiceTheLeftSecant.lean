import Noether
import Noether.Generated.SteffenSlopeIsAtMostTwiceTheLeftSecant

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: steffen_slope_is_at_most_twice_the_left_secant_never_positive stmt-hash=b4e3d48eb289
theorem steffen_slope_is_at_most_twice_the_left_secant_never_positive (x0 : ℝ) (x1 : ℝ) (x2 : ℝ) (y0 : ℝ) (y1 : ℝ) (y2 : ℝ) (hyp0 : x0 < x1) (hyp1 : x1 < x2) (hdom0 : ((x1 - x0)) ≠ 0) (hdom1 : ((x2 - x1)) ≠ 0) (hdom2 : (((x1 - x0) + (x2 - x1))) ≠ 0) :
    ((abs (((Real.sign ((y1 - y0) / (x1 - x0))) + (Real.sign ((y2 - y1) / (x2 - x1)))) * (min (min (abs ((y1 - y0) / (x1 - x0))) (abs ((y2 - y1) / (x2 - x1)))) ((0.5 : ℝ) * (abs (((((y1 - y0) / (x1 - x0)) * (x2 - x1)) + (((y2 - y1) / (x2 - x1)) * (x1 - x0))) / ((x1 - x0) + (x2 - x1)))))))) - ((2 : ℝ) * (abs ((y1 - y0) / (x1 - x0))))) ≤ (0 : ℝ) := by
  have sign : ∀ a : ℝ, |Real.sign a| ≤ 1 := by
    intro a
    rcases Real.sign_apply_eq a with h | h | h <;> rw [h] <;> norm_num
  have bound : ∀ a b m : ℝ,
      |(Real.sign a + Real.sign b) * min (min |a| |b|) (0.5 * |m|)| ≤ 2 * |a| := by
    intro a b m
    have least : 0 ≤ min (min |a| |b|) (0.5 * |m|) := by positivity
    have most : min (min |a| |b|) (0.5 * |m|) ≤ |a| := (min_le_left _ _).trans (min_le_left _ _)
    have both : |Real.sign a + Real.sign b| ≤ 2 := by
      linarith [abs_add_le (Real.sign a) (Real.sign b), sign a, sign b]
    rw [abs_mul, abs_of_nonneg least]
    exact mul_le_mul both most least (by norm_num)
  linarith [bound ((y1 - y0) / (x1 - x0)) ((y2 - y1) / (x2 - x1))
    (((y1 - y0) / (x1 - x0) * (x2 - x1) + (y2 - y1) / (x2 - x1) * (x1 - x0)) /
      (x1 - x0 + (x2 - x1)))]

end Noether.Generated
