import Noether
import Noether.Generated.RandomFeaturesSeeOnlyTheDistance

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: random_features_see_only_the_distance_is_zero stmt-hash=7a46d38e7002
theorem random_features_see_only_the_distance_is_zero (scale : ℝ) (w0 : ℝ) (w1 : ℝ) (x0 : ℝ) (x1 : ℝ) (y0 : ℝ) (y1 : ℝ) (hyp0 : scale > (0 : ℝ)) (hdom0 : (scale) ≠ 0) :
    (((((1 : ℝ) * (Real.cos (((x0 * w0) + (x1 * w1)) / scale))) * ((1 : ℝ) * (Real.cos (((y0 * w0) + (y1 * w1)) / scale)))) + (((1 : ℝ) * (Real.sin (((x0 * w0) + (x1 * w1)) / scale))) * ((1 : ℝ) * (Real.sin (((y0 * w0) + (y1 * w1)) / scale))))) - (Real.cos ((((x0 - y0) * w0) + ((x1 - y1) * w1)) / scale))) = (0 : ℝ) := by
  rw [show ((x0 - y0) * w0 + (x1 - y1) * w1) / scale =
      (x0 * w0 + x1 * w1) / scale - (y0 * w0 + y1 * w1) / scale by ring, Real.cos_sub]
  ring

end Noether.Generated
