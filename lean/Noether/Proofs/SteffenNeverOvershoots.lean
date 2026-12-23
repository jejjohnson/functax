import Noether
import Noether.Generated.SteffenNeverOvershoots

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: steffen_never_overshoots_never_positive stmt-hash=b7190163c984
theorem steffen_never_overshoots_never_positive (y0 : ℝ) (y1 : ℝ) (y2 : ℝ) (y3 : ℝ) (hyp0 : y0 < y1) (hyp1 : y1 < y2) (hyp2 : y2 < y3) (hdom0 : ((1 : ℝ)) ≠ 0) (hdom1 : ((2 : ℝ)) ≠ 0) (hdom2 : ((3 : ℝ)) ≠ 0) :
    ((if true then ((((y1 * (0.5 : ℝ)) + (y2 * (0.5 : ℝ))) + ((((Real.sign ((y1 - y0) / (1 : ℝ))) + (Real.sign ((y2 - y1) / (2 : ℝ)))) * (min (min (abs ((y1 - y0) / (1 : ℝ))) (abs ((y2 - y1) / (2 : ℝ)))) ((0.5 : ℝ) * (abs (((((y1 - y0) / (1 : ℝ)) * (2 : ℝ)) + (((y2 - y1) / (2 : ℝ)) * (1 : ℝ))) / (3 : ℝ)))))) * (0.25 : ℝ))) + ((((Real.sign ((y2 - y1) / (2 : ℝ))) + (Real.sign ((y3 - y2) / (1 : ℝ)))) * (min (min (abs ((y2 - y1) / (2 : ℝ))) (abs ((y3 - y2) / (1 : ℝ)))) ((0.5 : ℝ) * (abs (((((y2 - y1) / (2 : ℝ)) * (1 : ℝ)) + (((y3 - y2) / (1 : ℝ)) * (2 : ℝ))) / (3 : ℝ)))))) * ((-0.25) : ℝ))) else Noether.nan) - y2) ≤ (0 : ℝ) := by
  have h0 : 0 < (y1 - y0) / 1 := by linarith
  have h1 : 0 < (y2 - y1) / 2 := by linarith
  have h2 : 0 < (y3 - y2) / 1 := by linarith
  simp only [reduceIte, Real.sign_of_pos h0, Real.sign_of_pos h1, Real.sign_of_pos h2,
    abs_of_pos h0, abs_of_pos h1, abs_of_pos h2]
  -- the left slope is at most twice the secant, the right one is not negative
  have below : ∀ a b m : ℝ, min (min a b) (0.5 * |m|) ≤ b := fun a b m =>
    (min_le_left _ _).trans (min_le_right _ _)
  have above : ∀ a b m : ℝ, 0 < a → 0 < b → 0 ≤ min (min a b) (0.5 * |m|) := by
    intro a b m ha hb
    positivity
  linarith [below ((y1 - y0) / 1) ((y2 - y1) / 2) (((y1 - y0) / 1 * 2 + (y2 - y1) / 2 * 1) / 3),
    above ((y2 - y1) / 2) ((y3 - y2) / 1) (((y2 - y1) / 2 * 1 + (y3 - y2) / 1 * 2) / 3) h1 h2]

end Noether.Generated
