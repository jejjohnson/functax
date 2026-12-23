import Noether
import Noether.Generated.PchipSlopeIsAtMostThreeTimesTheLeftSecant

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: pchip_slope_is_at_most_three_times_the_left_secant_never_positive stmt-hash=4c949e6d874a
theorem pchip_slope_is_at_most_three_times_the_left_secant_never_positive (x0 : ℝ) (x1 : ℝ) (x2 : ℝ) (y0 : ℝ) (y1 : ℝ) (y2 : ℝ) (hyp0 : x0 < x1) (hyp1 : x1 < x2) (hyp2 : y0 < y1) (hyp3 : y1 < y2) (hdom0 : ((x1 - x0)) ≠ 0) (hdom1 : ((x2 - x1)) ≠ 0) (hdom2 : ((if (!(((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ))))) then ((((((2 : ℝ) * (x2 - x1)) + (x1 - x0)) / (if (!(((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ))))) then ((y1 - y0) / (x1 - x0)) else (1 : ℝ))) + (((x2 - x1) + ((2 : ℝ) * (x1 - x0))) / (if (!(((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ))))) then ((y2 - y1) / (x2 - x1)) else (1 : ℝ)))) / ((((2 : ℝ) * (x2 - x1)) + (x1 - x0)) + ((x2 - x1) + ((2 : ℝ) * (x1 - x0))))) else (1 : ℝ))) ≠ 0) (hdom3 : (((((2 : ℝ) * (x2 - x1)) + (x1 - x0)) + ((x2 - x1) + ((2 : ℝ) * (x1 - x0))))) ≠ 0) (hdom4 : ((if (!(((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ))))) then ((y1 - y0) / (x1 - x0)) else (1 : ℝ))) ≠ 0) (hdom5 : ((if (!(((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ))))) then ((y2 - y1) / (x2 - x1)) else (1 : ℝ))) ≠ 0) :
    ((if (((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ)))) then (0 : ℝ) else ((1 : ℝ) / (if (!(((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ))))) then ((((((2 : ℝ) * (x2 - x1)) + (x1 - x0)) / (if (!(((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ))))) then ((y1 - y0) / (x1 - x0)) else (1 : ℝ))) + (((x2 - x1) + ((2 : ℝ) * (x1 - x0))) / (if (!(((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ))))) then ((y2 - y1) / (x2 - x1)) else (1 : ℝ)))) / ((((2 : ℝ) * (x2 - x1)) + (x1 - x0)) + ((x2 - x1) + ((2 : ℝ) * (x1 - x0))))) else (1 : ℝ)))) - (((3 : ℝ) * (y1 - y0)) / (x1 - x0))) ≤ (0 : ℝ) := by
  have w0 : 0 < x1 - x0 := by linarith
  have w1 : 0 < x2 - x1 := by linarith
  have h0 : 0 < (y1 - y0) / (x1 - x0) := div_pos (by linarith) w0
  have h1 : 0 < (y2 - y1) / (x2 - x1) := div_pos (by linarith) w1
  simp only [Real.sign_of_pos h0, Real.sign_of_pos h1, h0.ne', h1.ne', ne_eq,
    not_true_eq_false, decide_false, Bool.or_false, Bool.not_false, reduceIte,
    Bool.false_eq_true]
  rw [mul_div_assoc]
  generalize (y1 - y0) / (x1 - x0) = a at h0 ⊢
  generalize (y2 - y1) / (x2 - x1) = b at h1 ⊢
  generalize x1 - x0 = v at w0 ⊢
  generalize x2 - x1 = w at w1 ⊢
  rw [sub_nonpos, div_le_iff₀ (by positivity)]
  have mean : 3 * a * (((2 * w + v) / a + (w + 2 * v) / b) / (2 * w + v + (w + 2 * v))) =
      1 + (w / (w + v) + (w + 2 * v) / (w + v) * (a / b)) := by
    field_simp
    ring
  have : 0 < w / (w + v) + (w + 2 * v) / (w + v) * (a / b) := by positivity
  linarith

end Noether.Generated
