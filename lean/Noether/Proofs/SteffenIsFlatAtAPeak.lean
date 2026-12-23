import Noether
import Noether.Generated.SteffenIsFlatAtAPeak

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: steffen_is_flat_at_a_peak_is_zero stmt-hash=2665004de480
theorem steffen_is_flat_at_a_peak_is_zero (x0 : ℝ) (x1 : ℝ) (x2 : ℝ) (y0 : ℝ) (y1 : ℝ) (y2 : ℝ) (hyp0 : x0 < x1) (hyp1 : x1 < x2) (hyp2 : y0 < y1) (hyp3 : y2 < y1) (hdom0 : ((x1 - x0)) ≠ 0) (hdom1 : ((x2 - x1)) ≠ 0) (hdom2 : (((x1 - x0) + (x2 - x1))) ≠ 0) :
    (((Real.sign ((y1 - y0) / (x1 - x0))) + (Real.sign ((y2 - y1) / (x2 - x1)))) * (min (min (abs ((y1 - y0) / (x1 - x0))) (abs ((y2 - y1) / (x2 - x1)))) ((0.5 : ℝ) * (abs (((((y1 - y0) / (x1 - x0)) * (x2 - x1)) + (((y2 - y1) / (x2 - x1)) * (x1 - x0))) / ((x1 - x0) + (x2 - x1))))))) = (0 : ℝ) := by
  have up : 0 < (y1 - y0) / (x1 - x0) := div_pos (by linarith) (by linarith)
  have down : (y2 - y1) / (x2 - x1) < 0 := div_neg_of_neg_of_pos (by linarith) (by linarith)
  rw [Real.sign_of_pos up, Real.sign_of_neg down, add_neg_cancel, zero_mul]

end Noether.Generated
