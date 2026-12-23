import Noether
import Noether.Generated.PchipKeepsALine

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: pchip_keeps_a_line_is_zero stmt-hash=1f02e79a93e4
theorem pchip_keeps_a_line_is_zero (x0 : ℝ) (x1 : ℝ) (x2 : ℝ) (a : ℝ) (b : ℝ) (hyp0 : x0 < x1) (hyp1 : x1 < x2) (hyp2 : b > (0 : ℝ)) (hdom0 : ((x1 - x0)) ≠ 0) (hdom1 : ((x2 - x1)) ≠ 0) (hdom2 : ((if (!(((decide ((Real.sign (((a + (b * x1)) - (a + (b * x0))) / (x1 - x0))) ≠ (Real.sign (((a + (b * x2)) - (a + (b * x1))) / (x2 - x1))))) || (decide ((((a + (b * x1)) - (a + (b * x0))) / (x1 - x0)) = (0 : ℝ)))) || (decide ((((a + (b * x2)) - (a + (b * x1))) / (x2 - x1)) = (0 : ℝ))))) then ((((((2 : ℝ) * (x2 - x1)) + (x1 - x0)) / (if (!(((decide ((Real.sign (((a + (b * x1)) - (a + (b * x0))) / (x1 - x0))) ≠ (Real.sign (((a + (b * x2)) - (a + (b * x1))) / (x2 - x1))))) || (decide ((((a + (b * x1)) - (a + (b * x0))) / (x1 - x0)) = (0 : ℝ)))) || (decide ((((a + (b * x2)) - (a + (b * x1))) / (x2 - x1)) = (0 : ℝ))))) then (((a + (b * x1)) - (a + (b * x0))) / (x1 - x0)) else (1 : ℝ))) + (((x2 - x1) + ((2 : ℝ) * (x1 - x0))) / (if (!(((decide ((Real.sign (((a + (b * x1)) - (a + (b * x0))) / (x1 - x0))) ≠ (Real.sign (((a + (b * x2)) - (a + (b * x1))) / (x2 - x1))))) || (decide ((((a + (b * x1)) - (a + (b * x0))) / (x1 - x0)) = (0 : ℝ)))) || (decide ((((a + (b * x2)) - (a + (b * x1))) / (x2 - x1)) = (0 : ℝ))))) then (((a + (b * x2)) - (a + (b * x1))) / (x2 - x1)) else (1 : ℝ)))) / ((((2 : ℝ) * (x2 - x1)) + (x1 - x0)) + ((x2 - x1) + ((2 : ℝ) * (x1 - x0))))) else (1 : ℝ))) ≠ 0) (hdom3 : (((((2 : ℝ) * (x2 - x1)) + (x1 - x0)) + ((x2 - x1) + ((2 : ℝ) * (x1 - x0))))) ≠ 0) (hdom4 : ((if (!(((decide ((Real.sign (((a + (b * x1)) - (a + (b * x0))) / (x1 - x0))) ≠ (Real.sign (((a + (b * x2)) - (a + (b * x1))) / (x2 - x1))))) || (decide ((((a + (b * x1)) - (a + (b * x0))) / (x1 - x0)) = (0 : ℝ)))) || (decide ((((a + (b * x2)) - (a + (b * x1))) / (x2 - x1)) = (0 : ℝ))))) then (((a + (b * x1)) - (a + (b * x0))) / (x1 - x0)) else (1 : ℝ))) ≠ 0) (hdom5 : ((if (!(((decide ((Real.sign (((a + (b * x1)) - (a + (b * x0))) / (x1 - x0))) ≠ (Real.sign (((a + (b * x2)) - (a + (b * x1))) / (x2 - x1))))) || (decide ((((a + (b * x1)) - (a + (b * x0))) / (x1 - x0)) = (0 : ℝ)))) || (decide ((((a + (b * x2)) - (a + (b * x1))) / (x2 - x1)) = (0 : ℝ))))) then (((a + (b * x2)) - (a + (b * x1))) / (x2 - x1)) else (1 : ℝ))) ≠ 0) :
    ((if (((decide ((Real.sign (((a + (b * x1)) - (a + (b * x0))) / (x1 - x0))) ≠ (Real.sign (((a + (b * x2)) - (a + (b * x1))) / (x2 - x1))))) || (decide ((((a + (b * x1)) - (a + (b * x0))) / (x1 - x0)) = (0 : ℝ)))) || (decide ((((a + (b * x2)) - (a + (b * x1))) / (x2 - x1)) = (0 : ℝ)))) then (0 : ℝ) else ((1 : ℝ) / (if (!(((decide ((Real.sign (((a + (b * x1)) - (a + (b * x0))) / (x1 - x0))) ≠ (Real.sign (((a + (b * x2)) - (a + (b * x1))) / (x2 - x1))))) || (decide ((((a + (b * x1)) - (a + (b * x0))) / (x1 - x0)) = (0 : ℝ)))) || (decide ((((a + (b * x2)) - (a + (b * x1))) / (x2 - x1)) = (0 : ℝ))))) then ((((((2 : ℝ) * (x2 - x1)) + (x1 - x0)) / (if (!(((decide ((Real.sign (((a + (b * x1)) - (a + (b * x0))) / (x1 - x0))) ≠ (Real.sign (((a + (b * x2)) - (a + (b * x1))) / (x2 - x1))))) || (decide ((((a + (b * x1)) - (a + (b * x0))) / (x1 - x0)) = (0 : ℝ)))) || (decide ((((a + (b * x2)) - (a + (b * x1))) / (x2 - x1)) = (0 : ℝ))))) then (((a + (b * x1)) - (a + (b * x0))) / (x1 - x0)) else (1 : ℝ))) + (((x2 - x1) + ((2 : ℝ) * (x1 - x0))) / (if (!(((decide ((Real.sign (((a + (b * x1)) - (a + (b * x0))) / (x1 - x0))) ≠ (Real.sign (((a + (b * x2)) - (a + (b * x1))) / (x2 - x1))))) || (decide ((((a + (b * x1)) - (a + (b * x0))) / (x1 - x0)) = (0 : ℝ)))) || (decide ((((a + (b * x2)) - (a + (b * x1))) / (x2 - x1)) = (0 : ℝ))))) then (((a + (b * x2)) - (a + (b * x1))) / (x2 - x1)) else (1 : ℝ)))) / ((((2 : ℝ) * (x2 - x1)) + (x1 - x0)) + ((x2 - x1) + ((2 : ℝ) * (x1 - x0))))) else (1 : ℝ)))) - b) = (0 : ℝ) := by
  have w0 : 0 < x1 - x0 := by linarith
  have w1 : 0 < x2 - x1 := by linarith
  have h0 : (a + b * x1 - (a + b * x0)) / (x1 - x0) = b := by
    field_simp
    ring
  have h1 : (a + b * x2 - (a + b * x1)) / (x2 - x1) = b := by
    field_simp
    ring
  have hb : 0 < b := hyp2
  simp only [h0, h1, hb.ne', ne_eq, not_true_eq_false, decide_false, Bool.or_false,
    Bool.not_false, reduceIte, Bool.false_eq_true]
  field_simp
  ring

end Noether.Generated
