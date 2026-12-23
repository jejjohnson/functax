import Noether
import Noether.Generated.PchipNeverOvershoots

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: pchip_never_overshoots_never_positive stmt-hash=bf28fb06182c
theorem pchip_never_overshoots_never_positive (y0 : ℝ) (y1 : ℝ) (y2 : ℝ) (y3 : ℝ) (hyp0 : y0 < y1) (hyp1 : y1 < y2) (hyp2 : y2 < y3) (hdom0 : ((1 : ℝ)) ≠ 0) (hdom1 : ((2 : ℝ)) ≠ 0) (hdom2 : ((if (!(((decide ((Real.sign ((y1 - y0) / (1 : ℝ))) ≠ (Real.sign ((y2 - y1) / (2 : ℝ))))) || (decide (((y1 - y0) / (1 : ℝ)) = (0 : ℝ)))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ))))) then ((((5 : ℝ) / (if (!(((decide ((Real.sign ((y1 - y0) / (1 : ℝ))) ≠ (Real.sign ((y2 - y1) / (2 : ℝ))))) || (decide (((y1 - y0) / (1 : ℝ)) = (0 : ℝ)))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ))))) then ((y1 - y0) / (1 : ℝ)) else (1 : ℝ))) + ((4 : ℝ) / (if (!(((decide ((Real.sign ((y1 - y0) / (1 : ℝ))) ≠ (Real.sign ((y2 - y1) / (2 : ℝ))))) || (decide (((y1 - y0) / (1 : ℝ)) = (0 : ℝ)))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ))))) then ((y2 - y1) / (2 : ℝ)) else (1 : ℝ)))) / (9 : ℝ)) else (1 : ℝ))) ≠ 0) (hdom3 : ((9 : ℝ)) ≠ 0) (hdom4 : ((if (!(((decide ((Real.sign ((y1 - y0) / (1 : ℝ))) ≠ (Real.sign ((y2 - y1) / (2 : ℝ))))) || (decide (((y1 - y0) / (1 : ℝ)) = (0 : ℝ)))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ))))) then ((y1 - y0) / (1 : ℝ)) else (1 : ℝ))) ≠ 0) (hdom5 : ((if (!(((decide ((Real.sign ((y1 - y0) / (1 : ℝ))) ≠ (Real.sign ((y2 - y1) / (2 : ℝ))))) || (decide (((y1 - y0) / (1 : ℝ)) = (0 : ℝ)))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ))))) then ((y2 - y1) / (2 : ℝ)) else (1 : ℝ))) ≠ 0) (hdom6 : ((if (!(((decide ((Real.sign ((y2 - y1) / (2 : ℝ))) ≠ (Real.sign ((y3 - y2) / (1 : ℝ))))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ)))) || (decide (((y3 - y2) / (1 : ℝ)) = (0 : ℝ))))) then ((((4 : ℝ) / (if (!(((decide ((Real.sign ((y2 - y1) / (2 : ℝ))) ≠ (Real.sign ((y3 - y2) / (1 : ℝ))))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ)))) || (decide (((y3 - y2) / (1 : ℝ)) = (0 : ℝ))))) then ((y2 - y1) / (2 : ℝ)) else (1 : ℝ))) + ((5 : ℝ) / (if (!(((decide ((Real.sign ((y2 - y1) / (2 : ℝ))) ≠ (Real.sign ((y3 - y2) / (1 : ℝ))))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ)))) || (decide (((y3 - y2) / (1 : ℝ)) = (0 : ℝ))))) then ((y3 - y2) / (1 : ℝ)) else (1 : ℝ)))) / (9 : ℝ)) else (1 : ℝ))) ≠ 0) (hdom7 : ((if (!(((decide ((Real.sign ((y2 - y1) / (2 : ℝ))) ≠ (Real.sign ((y3 - y2) / (1 : ℝ))))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ)))) || (decide (((y3 - y2) / (1 : ℝ)) = (0 : ℝ))))) then ((y2 - y1) / (2 : ℝ)) else (1 : ℝ))) ≠ 0) (hdom8 : ((if (!(((decide ((Real.sign ((y2 - y1) / (2 : ℝ))) ≠ (Real.sign ((y3 - y2) / (1 : ℝ))))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ)))) || (decide (((y3 - y2) / (1 : ℝ)) = (0 : ℝ))))) then ((y3 - y2) / (1 : ℝ)) else (1 : ℝ))) ≠ 0) :
    ((if true then ((((y1 * (0.5 : ℝ)) + (y2 * (0.5 : ℝ))) + ((if (((decide ((Real.sign ((y1 - y0) / (1 : ℝ))) ≠ (Real.sign ((y2 - y1) / (2 : ℝ))))) || (decide (((y1 - y0) / (1 : ℝ)) = (0 : ℝ)))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ)))) then (0 : ℝ) else ((1 : ℝ) / (if (!(((decide ((Real.sign ((y1 - y0) / (1 : ℝ))) ≠ (Real.sign ((y2 - y1) / (2 : ℝ))))) || (decide (((y1 - y0) / (1 : ℝ)) = (0 : ℝ)))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ))))) then ((((5 : ℝ) / (if (!(((decide ((Real.sign ((y1 - y0) / (1 : ℝ))) ≠ (Real.sign ((y2 - y1) / (2 : ℝ))))) || (decide (((y1 - y0) / (1 : ℝ)) = (0 : ℝ)))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ))))) then ((y1 - y0) / (1 : ℝ)) else (1 : ℝ))) + ((4 : ℝ) / (if (!(((decide ((Real.sign ((y1 - y0) / (1 : ℝ))) ≠ (Real.sign ((y2 - y1) / (2 : ℝ))))) || (decide (((y1 - y0) / (1 : ℝ)) = (0 : ℝ)))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ))))) then ((y2 - y1) / (2 : ℝ)) else (1 : ℝ)))) / (9 : ℝ)) else (1 : ℝ)))) * (0.25 : ℝ))) + ((if (((decide ((Real.sign ((y2 - y1) / (2 : ℝ))) ≠ (Real.sign ((y3 - y2) / (1 : ℝ))))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ)))) || (decide (((y3 - y2) / (1 : ℝ)) = (0 : ℝ)))) then (0 : ℝ) else ((1 : ℝ) / (if (!(((decide ((Real.sign ((y2 - y1) / (2 : ℝ))) ≠ (Real.sign ((y3 - y2) / (1 : ℝ))))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ)))) || (decide (((y3 - y2) / (1 : ℝ)) = (0 : ℝ))))) then ((((4 : ℝ) / (if (!(((decide ((Real.sign ((y2 - y1) / (2 : ℝ))) ≠ (Real.sign ((y3 - y2) / (1 : ℝ))))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ)))) || (decide (((y3 - y2) / (1 : ℝ)) = (0 : ℝ))))) then ((y2 - y1) / (2 : ℝ)) else (1 : ℝ))) + ((5 : ℝ) / (if (!(((decide ((Real.sign ((y2 - y1) / (2 : ℝ))) ≠ (Real.sign ((y3 - y2) / (1 : ℝ))))) || (decide (((y2 - y1) / (2 : ℝ)) = (0 : ℝ)))) || (decide (((y3 - y2) / (1 : ℝ)) = (0 : ℝ))))) then ((y3 - y2) / (1 : ℝ)) else (1 : ℝ)))) / (9 : ℝ)) else (1 : ℝ)))) * ((-0.25) : ℝ))) else Noether.nan) - y2) ≤ (0 : ℝ) := by
  have h0 : 0 < (y1 - y0) / 1 := by linarith
  have h1 : 0 < (y2 - y1) / 2 := by linarith
  have h2 : 0 < (y3 - y2) / 1 := by linarith
  simp only [Real.sign_of_pos h0, Real.sign_of_pos h1, Real.sign_of_pos h2, h0.ne', h1.ne',
    h2.ne', ne_eq, not_true_eq_false, decide_false, Bool.or_false, Bool.not_false, reduceIte,
    Bool.false_eq_true]
  -- the left slope is a weighted harmonic mean, so at most 9/4 of the secant
  have below : ∀ a b : ℝ, 0 < a → 0 < b → 1 / ((5 / a + 4 / b) / 9) ≤ 9 / 4 * b := by
    intro a b ha hb
    rw [div_le_iff₀ (by positivity)]
    have : 9 / 4 * b * ((5 / a + 4 / b) / 9) = 1 + 5 / 4 * (b / a) := by
      field_simp
      ring
    have : 0 < b / a := by positivity
    linarith
  have right : 0 ≤ 1 / ((4 / ((y2 - y1) / 2) + 5 / ((y3 - y2) / 1)) / 9) := by positivity
  linarith [below _ _ h0 h1]

end Noether.Generated
