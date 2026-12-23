import Noether
import Noether.Generated.PchipIsFlatAtAPeak

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: pchip_is_flat_at_a_peak_is_zero stmt-hash=6775c3f5ea90
theorem pchip_is_flat_at_a_peak_is_zero (x0 : ℝ) (x1 : ℝ) (x2 : ℝ) (y0 : ℝ) (y1 : ℝ) (y2 : ℝ) (hyp0 : x0 < x1) (hyp1 : x1 < x2) (hyp2 : y0 < y1) (hyp3 : y2 < y1) (hdom0 : ((x1 - x0)) ≠ 0) (hdom1 : ((x2 - x1)) ≠ 0) (hdom2 : ((if (!(((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ))))) then ((((((2 : ℝ) * (x2 - x1)) + (x1 - x0)) / (if (!(((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ))))) then ((y1 - y0) / (x1 - x0)) else (1 : ℝ))) + (((x2 - x1) + ((2 : ℝ) * (x1 - x0))) / (if (!(((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ))))) then ((y2 - y1) / (x2 - x1)) else (1 : ℝ)))) / ((((2 : ℝ) * (x2 - x1)) + (x1 - x0)) + ((x2 - x1) + ((2 : ℝ) * (x1 - x0))))) else (1 : ℝ))) ≠ 0) (hdom3 : (((((2 : ℝ) * (x2 - x1)) + (x1 - x0)) + ((x2 - x1) + ((2 : ℝ) * (x1 - x0))))) ≠ 0) (hdom4 : ((if (!(((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ))))) then ((y1 - y0) / (x1 - x0)) else (1 : ℝ))) ≠ 0) (hdom5 : ((if (!(((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ))))) then ((y2 - y1) / (x2 - x1)) else (1 : ℝ))) ≠ 0) :
    (if (((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ)))) then (0 : ℝ) else ((1 : ℝ) / (if (!(((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ))))) then ((((((2 : ℝ) * (x2 - x1)) + (x1 - x0)) / (if (!(((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ))))) then ((y1 - y0) / (x1 - x0)) else (1 : ℝ))) + (((x2 - x1) + ((2 : ℝ) * (x1 - x0))) / (if (!(((decide ((Real.sign ((y1 - y0) / (x1 - x0))) ≠ (Real.sign ((y2 - y1) / (x2 - x1))))) || (decide (((y1 - y0) / (x1 - x0)) = (0 : ℝ)))) || (decide (((y2 - y1) / (x2 - x1)) = (0 : ℝ))))) then ((y2 - y1) / (x2 - x1)) else (1 : ℝ)))) / ((((2 : ℝ) * (x2 - x1)) + (x1 - x0)) + ((x2 - x1) + ((2 : ℝ) * (x1 - x0))))) else (1 : ℝ)))) = (0 : ℝ) := by
  have up : 0 < (y1 - y0) / (x1 - x0) := div_pos (by linarith) (by linarith)
  have down : (y2 - y1) / (x2 - x1) < 0 := div_neg_of_neg_of_pos (by linarith) (by linarith)
  have turns : Real.sign ((y1 - y0) / (x1 - x0)) ≠ Real.sign ((y2 - y1) / (x2 - x1)) := by
    rw [Real.sign_of_pos up, Real.sign_of_neg down]
    norm_num
  simp only [turns, ne_eq, not_false_eq_true, decide_true, Bool.true_or, reduceIte]

end Noether.Generated
